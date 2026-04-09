"""Setup script for OK Runtime."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

setup(
    name="ok-runtime",
    version="0.1.0",
    description="Lightweight local LLM inference for old laptops (4GB/8GB/16GB RAM)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/ok-runtime",
    author="OK Runtime Team",
    author_email="ok-runtime@example.com",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
    ],
    extras_require={
        "full": [
            "psutil>=5.9",
            "sentencepiece>=0.1.99",
            "rich>=13.0",
            "flask>=2.3",
            "matplotlib>=3.7",
        ],
        "gpu": [
            "mlx>=0.6; sys_platform == 'darwin'",  # Metal (macOS only)
            "cupy-cuda12x>=12.0; sys_platform != 'darwin'",  # CUDA
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "ruff>=0.1",
            "mypy>=1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "tau=ok.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    keywords=[
        "llm",
        "inference",
        "local",
        "laptop",
        "lightweight",
        "moe",
        "flash-inference",
        "ssd-streaming",
    ],
    package_data={
        "ok": ["*.metal", "*.json", "*.md"],
    },
    include_package_data=True,
    zip_safe=False,
)
