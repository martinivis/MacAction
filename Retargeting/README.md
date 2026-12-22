# Retargeting

This directory contains the code used to retarget motion sequences stored in `.npy` format and animate the macaque avatar in Autodesk Maya.

The retargeting setup is specific to the avatar and rig used in this project. The avatar was commercially purchased and therefore cannot be shared as part of this repository. The unaltered macaque avatar can be found here:

https://www.cgtrader.com/3d-models/animal/mammal/realistic-monkey-fur-rigged

The code must be executed within the Maya Python environment (`mayapy`), as it relies on Maya-specific Python modules and commands. For an introduction to Python scripting in Maya, package management within the Maya environment, and the use of external Python tools and editors, please refer to Autodesk's Python-in-Maya documentation:

https://help.autodesk.com/view/MAYAUL/2025/ENU/?guid=GUID-C0F27A50-3DD6-454C-A4D1-9E3C44B3C990

For development, an external IDE such as PyCharm can be used together with the Maya Python interpreter (`mayapy`). Information on configuring Python interpreters in PyCharm can be found here:

https://www.jetbrains.com/help/pycharm/configuring-python-interpreter.html

The lists of avatar controllers and skeleton joints used during retargeting are defined in `utils.py`. The main animation logic is implemented in `animate_avatar`, which applies the retargeted motion sequence over time and generates the final avatar animation in Maya.

Because the retargeting pipeline depends on Maya's Python environment and APIs, reproducing or extending this workflow requires additional Maya-specific setup beyond the dependencies specified elsewhere in this repository.
