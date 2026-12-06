from setuptools import find_packages, setup


setup(
    name='gs-fpn',
    version='0.1.0',
    description='GS-FPN neck extension for MMDetection 2.28.2',
    packages=find_packages(),
    python_requires='>=3.7,<3.11',
    install_requires=[
        'mmcv-full>=1.3.17,<1.8.0',
        'mmdet==2.28.2',
    ],
    license='Apache-2.0',
    classifiers=[
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
    ],
    zip_safe=False)
