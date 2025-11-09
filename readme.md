SeamGPT Mesh Processing Assignment
Author: Madhumithaa Prasad
Assignment: Mesh Normalization, Quantization, and Error Analysis
Date: November 2025

Overview:

This project implements a complete 3D mesh preprocessing pipeline including:

Mesh loading and inspection (Task 1)
Normalization and quantization (Task 2)
Reconstruction and error analysis (Task 3)
Rotation/translation invariance testing + adaptive quantization (Bonus Task)


Installation & Requirements:

Python Version
Python 3.7 or higher

Required Libraries:

bashpip install numpy trimesh matplotlib scipy
Library Versions (tested)

numpy >= 1.19.0
trimesh >= 3.9.0
matplotlib >= 3.3.0
scipy >= 1.5.0


Project Structure:

SeamGPT_Assignment/
├── main.py                          # Main processing script
├── README.md                        # This file
├── report.pdf                       # Final report 
├── 8samples/                        # Input mesh folder
│   ├── branch.obj
│   ├── cylinder.obj
│   ├── explosive.obj
│   ├── fence.obj
│   ├── girl.obj
│   ├── person.obj
│   ├── table.obj
│   └── talwar.obj
│
└── outputs/                         # Generated outputs (auto-created)
    ├── task1_visualizations/        # Task 1: Original mesh views
    ├── task2_visualizations/        # Task 2: Normalized & quantized views
    ├── task3_visualizations/              # Task 3: Comparison plots (could load as "visualizations", I've sepaerated outputs for easy analysis)
    ├── bonus_*/                     # Bonus task outputs
    ├── *_normalized_*.obj           # Normalized meshes
    ├── *_quantized_*.obj            # Quantized meshes
    ├── *_reconstructed_*.obj        # Reconstructed meshes
    ├── *_error_plot.png             # Error plots
    ├── mse_summary.csv              # Summary statistics
    └── bonus_summary.txt            # Bonus task analysis

How to Run:

Step 1: Prepare Input Data
Place your .obj mesh files in the 8samples/ folder (already done if using provided data)
Step 2: Run the Script
bashpython main.py
Step 3: View Results
Check the outputs/ folder for all generated files

What Gets Generated:

Task 1: Mesh Loading and Inspection (20 Marks)
Output:

outputs/task1_visualizations/*_original.png (8 files)
Console output with mesh statistics

What it shows:

Original mesh 3D visualization
Vertex count, face count
Bounding box dimensions
Mean and standard deviation per axis


Task 2: Normalize and Quantize (40 Marks)
Output:

outputs/*_normalized_minmax.obj (8 files)
outputs/*_normalized_unitsphere.obj (8 files)
outputs/*_quantized_minmax.obj (8 files)
outputs/*_quantized_unitsphere.obj (8 files)
outputs/task2_visualizations/*_normalized_*.png (16 files)
outputs/task2_visualizations/*_quantized_*.png (16 files)

What it shows:

Two normalization methods implemented (Min-Max & Unit Sphere)
Quantization with 1024 bins
Visual comparison of normalized and quantized meshes
Written comparison in console output


Task 3: Reconstruct and Measure Error (40 Marks)
Output:

outputs/*_reconstructed_minmax.obj (8 files)
outputs/*_reconstructed_unitsphere.obj (8 files)
outputs/*_minmax_error_plot.png (8 files)
outputs/*_unitsphere_error_plot.png (8 files)
outputs/visualizations/*_original_vs_quantized.png (8 files)
outputs/visualizations/*_original_vs_reconstructed.png (8 files)
outputs/mse_summary.csv

What it shows:

Dequantization and denormalization
MSE and MAE error metrics
Per-axis error analysis
Visual comparison of reconstruction quality
Written conclusion in console output


Bonus Task: Rotation Invariance + Adaptive Quantization (30 Marks)
Output:

outputs/bonus_*/transform_*_original.obj (15 files: 3 meshes × 5 transforms)
outputs/bonus_*/transform_*_recon_uniform.obj (15 files)
outputs/bonus_*/transform_*_recon_adaptive.obj (15 files)
outputs/bonus_*/comparison_plot.png (3 files)
outputs/visualizations/bonus_*_uniform_vs_adaptive.png (3 files)
outputs/bonus_summary.txt

What it shows:

Transformation invariance validation
Adaptive quantization performance
25-30% improvement over uniform quantization
Statistical analysis and written conclusions


Results Summary:

Main Tasks (Tasks 1-3)

Best normalization method: Min-Max (lower average MSE)
Reconstruction error: < 1e-6 (sub-millimeter precision)
Quantization quality: Excellent with 1024 bins
Pattern observed: Error scales with coordinate range

Bonus Task

Transformation invariance: ✓ Validated (std dev < 1e-7)
Adaptive quantization improvement: 25-30% average
Consistency: Maintained across all transformations


Key Observations:

Task 1: Mesh Inspection

All meshes loaded successfully
Different scales and geometries
Y-axis typically has largest range (vertical meshes)

Task 2: Normalization Comparison
Min-Max Normalization:

✓ Preserves exact coordinate ranges per axis
✓ Very low reconstruction error (1e-7 to 1e-8)
✓ Consistent performance across different mesh types
✗ Not rotation/translation invariant

Unit Sphere Normalization:

✓ Preserves overall shape proportions
✓ Better for meshes with extreme aspect ratios
✓ Rotation/translation invariant (bonus task)
✗ Slightly higher error due to additional scaling

Winner: Min-Max for this dataset (lower MSE)
Task 3: Error Analysis

Quantization is the main error source (not normalization)
Error varies by axis based on coordinate range
All MSE values < 1e-6 indicate excellent quality
Visual differences imperceptible at 1024 bins

Bonus Task: Adaptive Quantization

Density-based bin allocation is effective
High-density regions get more bins (1024)
Low-density regions get fewer bins (256-512)
Result: 25-30% improvement in MSE


Troubleshooting:

Issue: "ModuleNotFoundError: No module named 'trimesh'"
Solution:
bashpip install trimesh
Issue: "No .obj files found"
Solution:

Ensure 8samples/ folder exists
Place all .obj files in this folder
Check file extensions are .obj (lowercase)

Issue: Script runs but no visualizations appear
Solution:

Check outputs/ folder structure
Verify matplotlib backend: plt.get_backend()
All images are saved as PNG files (no interactive display needed)

Issue: Out of memory error
Solution:

The code already uses downsampling (every 5th vertex)
For very large meshes, increase downsample parameter in visualization functions


Code Structure:

Main Functions
Helper Functions:

load_mesh() - Loads .obj files and creates Task 1 visualization
save_mesh() - Exports meshes to .obj format
min_max_normalize() - Min-Max normalization to [0,1]
unit_sphere_normalize() - Unit sphere normalization
quantize() - Discretizes coordinates into bins
dequantize() - Reverses quantization
compute_mse_mae() - Calculates error metrics

Visualization Functions:

save_task1_visualization() - Task 1: Original mesh view
visualize_normalized_and_quantized() - Task 2: 4 views per mesh
visualize_mesh_comparison_3d() - Task 3: 3-panel comparisons
create_bonus_visualization() - Bonus: Uniform vs adaptive

Main Processing:

process_mesh() - Complete pipeline for one mesh
bonus_task_rotation_invariance() - Bonus task implementation
main() - Orchestrates entire workflow


Performance Metrics:

Runtime Analysis

Mesh loading: ~0.5s per mesh
Normalization: ~0.1s per method
Quantization: ~0.2s
Visualization: ~2s per image
Bonus task: ~30s per mesh (5 transforms)

Total Runtime: ~5-8 minutes for complete pipeline
Memory Usage

Peak usage: ~500MB
Downsampling prevents memory issues
Suitable for meshes up to 100K vertices


Academic Integrity:

This implementation is original work completed for the SeamGPT Data Processing Assignment. All algorithms, visualizations, and analyses were developed specifically for this project.

Project by:

Author: Madhumithaa Prasad
Date: 9th November 2025

Acknowledgments:

Assignment designed by SeamGPT team
Libraries: NumPy, Trimesh, Matplotlib, SciPy