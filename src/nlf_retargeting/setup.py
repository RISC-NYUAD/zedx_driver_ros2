from glob import glob
import os
from setuptools import find_packages, setup

package_name = "nlf_retargeting"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="John Abanes",
    maintainer_email="john.abanes@nyu.edu",
    description="Real-time RGB human-to-G1 upper-body retargeting via NLF + GMR.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "nlf_retargeting_node = nlf_retargeting.node:main",
        ],
    },
)
