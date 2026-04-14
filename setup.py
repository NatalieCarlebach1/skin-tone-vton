from setuptools import setup, find_packages

setup(
    name="skin_tone_vton",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
)
