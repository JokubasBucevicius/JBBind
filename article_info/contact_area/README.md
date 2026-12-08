# contact_area

How much of the binding-site contact area each method predicts, against how many binding residues (article Figure 4, c40).

- `score_area.py`: scores every method on the residues all of them cover. A residue's contact area is its Voronoi face area with the task's partner (protein or nucleic acid). Each method flags as many residues as there are true sites; the script reports the share of true sites flagged (residue recall) and the share of true contact area flagged (area recall), with 95% chain-bootstrap intervals and paired differences.
- `score_baselines.py`: residue-level joins for our models and the published methods (ScanNet, MPBind, GraphBind, EquiPNAS), imported by `score_area.py`.
- `plot_contact_area.py`: draws `../visualizations/Figure_04_contact_area.png` from the CSVs.
- `area_recall.csv`: residue and area recall per task and method. `area_recall_bins.csv`: share of sites flagged per contact-area bin. `area_distribution.csv`: interface residues and contact area per bin. `area_paired.csv`: our models minus each published method.

Paths in the scoring scripts are hard-coded to the original cluster layout; they need the test graphs, the models' predictions and the published methods' outputs, which are too large to keep here. The plot script needs only the CSVs.
