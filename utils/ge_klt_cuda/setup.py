from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='ge_klt_cuda',
    ext_modules=[
        CUDAExtension('ge_klt_cuda', [
            'ge_klt_cuda.cpp',
            'ge_klt_kernel.cu',
        ])
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
