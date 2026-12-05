# Python code to generate symmetric grid diagram

This repository contains the Py code to generate any symmetric grid diagram up to any size, to be run needs these library:
- csv
- itertools
- multiprocessing
- os
- re
- sys
- time
- dataclasses
- typing
- matplotlib.pyplot
- numpy
- GridPythonModule
- sage.all

To generate the grid on your own you need the dataset from [knotinfo](https://knotinfo.org/) downloading the following informitions:
- Name
- Crossing Number
- Signature
- Arc Index
- Jones (vector)
- Volume
- Grid Notation

Even though you can generate grids up to anysize I wouldn't reccomend going above n=11, it took me 15 hours on my laptop for n=11. The complexity is O(n!<sup>2</sup>) so it scales pretty fast
