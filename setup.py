from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).resolve().parent


def parse_requirements(filename):
    lines = (HERE / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


reqs = parse_requirements("requirements.txt")

setup(
   name='CREvaluator',
    version='0.1.0',
    description='Metrics for evaluating continual-learning experiments',
   author='Sefika Efeoglu',
   author_email='sefikaefeoglu@gmail.com',
    packages=find_packages(exclude=("tests", "tests.*")),
    long_description=(HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires='>=3.10',
   install_requires=reqs,
   classifiers=[
       'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
       'License :: OSI Approved :: MIT License',
       'Operating System :: OS Independent',
       'Programming Language :: Python :: 3',
       'Programming Language :: Python :: 3.10',
       'Programming Language :: Python :: 3.11',
       'Programming Language :: Python :: 3.12',
       'Programming Language :: Python :: 3.13',
    ],
)