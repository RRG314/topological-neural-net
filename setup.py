"""
Setup configuration for Topological Neural Network package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the long description from README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="topological-neural-network",
    version="1.0.0",
    author="Steven Reid",
    author_email="",
    description="Physics-inspired deep learning framework with MHD closure",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/RRG314/topological-neural-net",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    keywords="neural-network, physics-inspired, magnetohydrodynamics, deep-learning, pytorch",
    project_urls={
        "Bug Reports": "https://github.com/RRG314/topological-neural-net/issues",
        "Source": "https://github.com/RRG314/topological-neural-net",
    },
)
