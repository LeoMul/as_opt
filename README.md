# as_opt

Optimizes autostructure runs against a set of input levels. 

The file opt.dat contains the LV numbers and desired energy values for them. 

The file opt.json is created by running 

```
python3 auto_opt.py > opt.json
```

and is an input where you must specify the orbitals to be optimized and their initial scaling parameter. Run by,
```
python3 auto_opt.py --json opt.json
```