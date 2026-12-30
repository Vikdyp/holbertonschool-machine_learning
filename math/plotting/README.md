# Plotting with Matplotlib

The numbered functions cover line plots, scatter plots, logarithmic
scales, radioactive decay, grade histograms, subplots and stacked bars.
Import a module and call its plotting function to display a figure.

The mountain elevation plot uses 2,000 sampled locations and maps height
to color. Run it from this directory with
`python3 -c "__import__('100-gradient').gradient()"`.

For the Iris projection, save the course dataset as `pca.npz` in the
working directory and run `python3 101-pca.py`. The script centers the
measurements, projects them onto three principal axes, and colors each
point by species. The dataset stays outside version control.

The course environment uses NumPy 1.25.2 and Matplotlib 3.8.3.
