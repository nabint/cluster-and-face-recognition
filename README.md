# Homework 3

Question 1 compares five ways to cluster data. Question 2 aligns face photos using eye marks and compares PCA with Fisherfaces.

## How to run

Open a terminal in the homework3_code folder. If you are in the main project folder, run this first.

    cd homework3_code

Install the packages once.

    python -m pip install -r requirements.txt

For Question 1, run this command.

    python clustering_comparison.py

For Question 2, run this command.

    python face_comparison.py

If your computer uses python3, replace python with python3 in the install and run commands. Both scripts run without extra arguments.

## Where to find the results

The data folder contains the face photos and saved eye marks. Both scripts put their tables in results/csv and their graphs in results/visualizations. Figure 1 in the Question 1 report shows all five clustering methods on the same data.

## Marking the eyes yourself

Question 2 uses the saved marks by default. To make your own, set ANNOTATE_EYES = True in face_comparison.py and run it in a desktop Python session. Click the eye on the left side of the photo, then click the one on the right. Press Enter to keep the points or type r to try again. The new points are saved in data/my_eye_anchors.csv.

To use your new marks, set ANNOTATE_EYES = False and ANCHORS = NEW_ANCHORS, then run Question 2 again.