"""Reconstruct the serial reference and build isolated H100 study kernels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess

import jax.ffi

SRC = Path(__file__).resolve().parents[1] / "flashtda/cuda"


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"source mismatch for {old!r}")
    return s.replace(old, new)


def telemetry(s, dim):
    # Diagnostic builds only. Store the raw width in the status field
    # instead of reducing. No status, including 1, should trigger a retry.
    s = replace(s, "if (auto err=cudaGetLastError()) return int(err);", "return int(cudaGetLastError());")
    if dim == 2:
        return replace(s, "if (w.last<0 || !count)", "if (!t) *status=w.last<0 ? 0 : count; return;\n    if (w.last<0 || !count)")
    s = replace(s, "h<32 && k<=128", "h<32")
    start = s.index("if (k==128)")
    return s[:start] + s[s.index("++k;\n                }", start):].replace("*status=k>128;", "*status=k;").replace("if (w.births>128)", "return; if (w.births>128)")


def adaptive(s, dim):
    if dim == 2:
        return replace(s, ": reduce_wide<3>", ": words<=64 ? reduce_wide<2>(used,rho,piv,words,a,b,c,d0)\n                                        : reduce_wide<3>")
    start = s.index("    if (t<32) w.events[t]=0;", s.index("if (!w.births) return;"))
    end = s.index("    *status=2;", start)
    # Same ordered elimination, with a single 64-bit scalar instead of Label.
    narrow = s[start:end].replace("Label", "Word").replace("g.highest()", "63-__clzll(g)")
    import re
    narrow = re.sub(r'w\.(?:rho|pivot)\[(?:w\.rank\[[^\]]+\]|[a-z])\]', r'\g<0>.lo', narrow)
    return s[:start]+"    if (w.births<=64) {\n"+narrow+"    } else {\n"+s[start:end]+"    }\n"+s[end:]


def parallel(s, dim, version):
    workers = int(version.removeprefix("p"))
    if workers not in (4, 8, 16):
        raise ValueError(version)
    # Each retry block gets disjoint storage and visits a permutation of
    # one index per tile. Rotate the offset to avoid pinning pairs of
    # reference/student clouds with equal indices to one worker.
    s = replace(s, "for (int b=0;b<batch;++b) {", f"""
    constexpr int workers={workers};
    for (long long tile=0;tile<batch;tile+=workers) {{
        long long b=tile+((blockIdx.x+tile/workers)%workers);
        if (b>=batch) continue;""")
    if dim == 1:
        s = replace(s, "Word* rho=mask+2016LL*batch;",
                    "Word* rho=mask+2016LL*(batch+64LL*blockIdx.x);")
    else:
        s = replace(s, "scratch+1LL*T*batch);", "scratch+1LL*T*(batch+2LL*W*blockIdx.x));")
    return replace(s, "<<<1,128,0,stream>>>", f"<<<{workers},128,0,stream>>>")


def compact(s, dim, version):
    workers = 16
    s = parallel(s, dim, "p16")
    if dim == 1:
        # An edge with no earlier common neighbor cannot close a triangle.
        # These edges are triangle-free, at most 64^2/4 = 1024, so even
        # before forest subtraction 16 words per label are sufficient.
        part = s.index("__device__ void wide64")
        top, body = s[:part], s[part:]
        for old, new in [("2016*32", "2016*16"), ("cut*32", "cut*16"),
                         ("rho[r*32+", "rho[r*16+"), ("rho[32*", "rho[16*"),
                         ("pivot[32*", "pivot[16*"), ("if (t>=32) return;", "if (t>=16) return;"),
                         ("all=0xffffffffu", "all=0xffffu"),
                         ("mask+2016LL*(batch+64LL*blockIdx.x)", "mask+2016LL*batch+48640LL*blockIdx.x")]:
            if old not in body:
                raise ValueError(old)
            body = body.replace(old, new)
        return top+body, (workers*48640+2015)//2016
    # Only pay for 20 words per active block. For larger cases an extra
    # launch reuses the same space serially. The force variant lowers
    # the cap to 12 to exercise the spill path in the test fixtures.
    limit = 12 if version == "force" else 20
    chunk = limit * (4960 + 64*limit)
    slots = max(156, (workers*chunk+4959)//4960)
    s = replace(s, "template<bool Wide>\n__device__ void solve",
                "template<bool Wide, int Limit=W>\n__device__ void solve")
    s = replace(s, "Word* rho=Wide", """if (Wide && words>Limit) { if (!t) *status=1; return; }
    Word* rho=Wide""")
    s = replace(s, "extra+T*W", "extra+T*Limit")
    s = replace(s, "solve<true>(", f"solve<true,{limit}>(")
    s = replace(s, "scratch+1LL*T*(batch+2LL*W*blockIdx.x)", f"scratch+1LL*T*batch+{chunk}LL*blockIdx.x")
    s = replace(s, "#ifndef FLASHTDA_FATBIN", """
extern "C" __global__ void spill32(const float* d,float* out,int* status,Word* scratch,int batch) {
    for (int b=0;b<batch;++b) {
        if (!__syncthreads_or(threadIdx.x==0 && status[b]==1)) continue;
        solve<true>(d+1024LL*b,out+1024LL*b,status+b,scratch+1LL*T*b,scratch+1LL*T*batch);
        __syncthreads();
    }
}
#ifndef FLASHTDA_FATBIN""")
    s = replace(s, "    return int(cudaGetLastError());", """    if (auto err=cudaGetLastError()) return int(err);
    spill32<<<1,128,0,stream>>>(d,out,status,scratch,batch);
    return int(cudaGetLastError());""")
    return s, slots


def make_kernel(dim, version, out, nvcc, arch):
    src = (out/"serial"/f"h{dim}_counts.cu").read_text()
    slots = (64 if dim == 1 else 156) * (int(version[1:]) if version[1:].isdigit() else 1)
    if version == "width":
        src = telemetry(src, dim)
    elif version in ("pad2", "pad3"):
        # Diagnostic control. Shift the live coordinates by 2048 bits
        # on wide H2 cases to exercise the otherwise unobserved stripe.
        if dim != 2:
            raise ValueError("padding is only defined for H2")
        if version == "pad2":
            src = adaptive(src, dim)
        marker = "Scan(scan).ExclusiveSum(critical,before,count);"
        src = replace(src, marker, marker + """
    if (Wide && count>64 && count<=2048) { before+=2048; count+=2048; }""")
    elif version == "adaptive":
        src = adaptive(src, dim)
    elif version in ("compact", "force"):
        src, slots = compact(src, dim, version)
    elif version != "base":
        src = parallel(src, dim, version)
    src += f'\nextern "C" int study_slots() {{ return {slots}; }}\n'
    prefix = out/f"h{dim}_{version}"
    prefix.with_suffix(".cu").write_text(src)
    with prefix.with_suffix(".log").open("w") as log:
        subprocess.run([nvcc,"-std=c++17","-O3","-Xcompiler=-fPIC",f"-arch={arch}","-Xptxas=-v",
                        "-c", prefix.with_suffix(".cu"),"-o",prefix.with_suffix(".o")],
                       stdout=log, stderr=log, check=True)
        ffi = out/f"h{dim}_ffi.o"
        subprocess.run([nvcc,"-shared",f"-arch={arch}",prefix.with_suffix(".o"),ffi,
                        "-o",prefix.with_suffix(".so")], stdout=log, stderr=log, check=True)
    print(prefix, flush=True)


def build(out, versions, arch):
    nvcc = shutil.which(os.getenv("NVCC", "nvcc"))
    cuda = Path(nvcc).resolve().parents[1] / "include"
    out.mkdir(parents=True, exist_ok=True)
    # Only the copied sources are patched. The serial ABI and workspace
    # in this study predate the smaller production allocation.
    serial = out / "serial"
    serial.mkdir(exist_ok=True)
    for path in SRC.glob("h[12]_counts*"):
        shutil.copyfile(path, serial/path.name)
    delta = Path(__file__).resolve().with_name("retry_serial.patch")
    subprocess.run(["patch","--batch","--fuzz=0","-p0","-i",delta], cwd=serial, check=True)

    def ffi(dim):
        code = (serial/f"h{dim}_counts_ffi.cc").read_text()
        code = 'extern "C" int study_slots();\n' + replace(
            code, f"shape[0]+{64 if dim == 1 else 156}", "shape[0]+study_slots()")
        (out/f"h{dim}_ffi.cc").write_text(code)
        with (out/f"h{dim}_ffi.log").open("w") as log:
            subprocess.run([os.getenv("CXX","c++"),"-std=c++17","-O2","-fPIC",
                            f"-I{cuda}", f"-I{jax.ffi.include_dir()}", "-c",
                            out/f"h{dim}_ffi.cc","-o",out/f"h{dim}_ffi.o"],
                           stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(ffi,[1,2]))
        jobs = [pool.submit(make_kernel, dim, ver, out, nvcc, arch)
                for ver in versions for dim in (1,2) if dim == 2 or ver not in ("pad2", "pad3", "force")]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--arch", default="sm_90")
    args = parser.parse_args()
    build(args.out, args.versions, args.arch)
