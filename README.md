# MacAction
Repository containing code for the paper: 
MacAction: Realistic 3D macaque body animation based on multi-camera markerless motion capture
https://www.biorxiv.org/content/10.1101/2024.01.29.577734v2


## Installation
Assuming, you have conda installed:

Open your terminal, and clone the project repository by running:
```code
git clone https://github.com/martinivis/MacAction.git
```
Then navigate to the repository.

Use the `environment.yml` file provided in the project's root directory to create a Conda environment. Run the following command:
```code
conda env create -f environment.yml
```

## Data
To run code examples, please first download the data 
[here](https://fdat.uni-tuebingen.de/records/rpk9s-1rg22?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImFmODc2ZDNlLTBhNDAtNDVkZS04NTFiLWE1N2E3ZjNlZWFhMCIsImRhdGEiOnt9LCJyYW5kb20iOiJjMWU4NGNlZDZkMDRhOTU5ODdiMGY5NzBlYzVlNjhiYSJ9.I4jLvI537qRFFcO1Msb8eQs_5T2VBo2Bbx_f8oPeCE59DpqDLiATtiRFUmB3pDOSH6UhytR610_5Pn5kPiG3rQ) (or if not available via this [mirror](https://nx115578.your-storageshare.de/s/AEHHT6TGT2nEMNm))
and put the data in a root-folder **data** in this project.

```
MacAction
│   README.md
│   AnimLabel
│   └───executables
|   KeypointTracking
|   MotionCapture
│   └───executables
|   Retargeting    
│   UncannyValley
└───data
│   └───AnimLabel
│   └───MotionCapture
│   └───UncannyValley
```
## Running scripts
Afterwards activate your environment, navigate to the executables folder and run the scripts by:
```code
python script_name.py
```
or execute and alter them from your favourite IDE. To execute **_run_labeling.py_**, please first extract images with 
the frame extractor **_run_frame_extraction.py_**!

## AnimLabel Software
Three scripts that can be executed.

1. _run_frame_extraction.py_: Extract frames from a video so you can label them, extract f.ex. frame 250
2. _run_labeling.py_: Run the multi-animal multi-view labeling pipeline with reprojection and epipolar lines
3. _gamma_and_compression.py_: Gamma correct, resize, and compress videos.  

FrameExtractor - Usage: Extract frames of an action that you want to track
- &larr; and &rarr; : Navigate frames within a video
- &uarr; and &darr; : Navigate the cameras within the scene for a specific frame
- r : Retrieve the current frame across cameras and save it to disc
- +: Increase the number of frames to move in time by 1
- -: Decrease the number of frames to move in time by 1
- e: Exit the application

AnimLabel - Usage: Label an action that you extracted frames of, Start with the first frame and click the markers from multiple views of the same location, then move to the next marker by pressing n, continue until done. re-projections appear after two clicked points and epipolar lines can help (toggle t) for labeling. Changing the individual can be achieved by pressing i, and the keyframe to label with arrow keys. Afterwards, save the data by pressing d.

- &larr; and &rarr; : Navigate frames within a video
- Mouse click: Click a point and make it marked
- Mouse wheel: Zoom in and out
- Mouse wheel pushed: Pan across the image
- c: After re-arranging the camera windows for labeling, press c to save the configuration for continuing labeling in the same configuration the next time
- m: Toggle the current marker to be labeled or not labeled
- After one clicked point: epipolar lines are visible if (on, toogle with t)
- After two clicked points, the points are reprojected into other views
- n: Next marker to label, only if mean pixel error is below 5
- 0-9: Mapping to the markers by number
- a: Change to a higher marker cycle
- i: Change individual to label
- d: Save the labels
- e: Exit the application and backup labels with timestamp

## MotionCapture
_generate_animations.py_: Creates matplotlib animations for visualization of the tracked 3d trajectories of the two actions used for the uncanny valley analysis
## UncannyValley
_EyeFixationAnalysis.ipynb_: A jupyter notebook that loads all data from the experiment, processes or pre-loads the processed data, and generates the plots of the paper

# Supporting Information
In addition to this repository, you can find additional data and statistical testing at [Zenodo](https://doi.org/10.5281/zenodo.20490287) (or if not available via this [mirror](https://nx115578.your-storageshare.de/s/9m9s2PpJFJ2Enxq)) that contains: retargeting scripts for Maya, protocols for 3D scene generation, labeled data used to train the keypoint tracking algorithms, and materials for the low-level visual feature analyses.

# Acknowledgements

This repository builds upon and interfaces with several open-source markerless motion capture and pose estimation frameworks. In particular, parts of the keypoint tracking and motion capture workflow make use of **DeepLabCut (DLC)**, **Anipose**, and **DANNCE**. We gratefully acknowledge the authors and maintainers of these projects.

* DeepLabCut: https://github.com/DeepLabCut/DeepLabCut
* Anipose: https://github.com/lambdaloop/anipose
* DANNCE: https://github.com/spoonsso/dannce

Please refer to the respective repositories and publications for installation instructions, documentation, licensing information, and citation guidelines.


# Citing
If you find the code useful for your research, please consider citing the following paper:

```bibtex
@article{10.1371/journal.pbio.3003880,
    doi = {10.1371/journal.pbio.3003880},
    author = {Martini, Lucas M. AND Bognár, Anna AND Vogels, Rufin AND Giese, Martin A.},
    journal = {PLOS Biology},
    publisher = {Public Library of Science},
    title = {Realistic monkey body animation reveals an uncanny valley in macaque body perception},
    year = {2026},
    month = {07},
    volume = {24},
    url = {https://doi.org/10.1371/journal.pbio.3003880},
    pages = {1-24},
    number = {7},
}
```