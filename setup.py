"""A setuptools based setup module.
See:
https://packaging.python.org/en/latest/distributing.html
https://github.com/pypa/sampleproject
"""

# Always prefer setuptools over distutils
import re
from setuptools import setup, find_packages
from codecs import open
from os import path

here = path.abspath(path.dirname(__file__))

# Get the long description from the README file
with open(path.join(here, 'README.rst'), encoding='utf-8') as f:
    long_description = f.read()

with open('requirements.txt') as f:
    requirements = f.read().splitlines()

VERSION_FILE = path.join(here, 'deeppurpose', 'version.py')

def get_version():
    with open(VERSION_FILE, 'r') as f:
        content = f.read()
    match = re.search(r'^__version__\s*=\s*[\'"]([^\'"]*)[\'"]', content, re.M)
    if not match:
        raise RuntimeError(f'Unable to find version string in {VERSION_FILE}')
    return match.group(1)

setup(
    name='scipion-chem-deeppurpose',
    version=get_version(),
    description='Scipion framework plugin for the use of DeepPurpose deep learning models for '
                'drug-target interaction and compound property prediction',
    long_description=long_description,
    url='https://github.com/scipion-chem/scipion-chem-deeppurpose',
    author='Joaquin Algorta',
    author_email='joaquin.algorta@cnb.csic.es',
    keywords='scipion pdb scipion-3 virtual-screening admet',
    packages=find_packages(),
    install_requires=[requirements],
    include_package_data=True,
    package_data={
       'deeppurpose': ['protocols.conf', 'scripts/*.py'],
    },
    entry_points={
        'pyworkflow.plugin': 'deeppurpose = deeppurpose'
    }
)
