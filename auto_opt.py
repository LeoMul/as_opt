#!/Users/leomulholland/miniforge3/bin/python3.12
import sys
import os 
import json 
import argparse

import scipy as scipy
from library import * 

parser = argparse.ArgumentParser()
parser.add_argument('-f', '--json', help='Path of JSON for fitting.')
parser.add_argument('-m', '--min', help='Path of JSON for variational minimizing.')

args = parser.parse_args()

def main(input:Input):

    #parse the input into the as class
    run = autostructure_opt(
        input.path_to_nist_data,
        input.total_lam,
        input.orbital_indices_to_be_optimized,
        input.starting_point_lamda,
        input.remaining_lambda,
        input.old_das,
        input.ic,
        input.num_levels_in_as,
        input.num_csf_in_as
        )
    
    bounds = []
    for ii in range(0,len(run.orbital_indices_to_be_optimized)):
        bounds.append((0.0,np.inf))
#        bounds.append((0.7,1.35))
    
    if not(args.min):
    
        optimized_as_run = scipy.optimize.minimize(
                                                   run.cost_function,
                                                   run.starting_point_lamda, 
                                                   options={'eps':0.01},
                                                   method = 'L-BFGS-B',
                                                   bounds = bounds
                                                   )
    else:
        print('in min')
        optimized_as_run = scipy.optimize.minimize(
                                           run.costFunctionBinding,
                                           run.starting_point_lamda, 
                                           options={'eps':0.01},
                                           method = 'Nelder-Mead',
                                           bounds = bounds
                                           )
        
    print(optimized_as_run)
    save_das()


if (not args.json) and (not args.min):
    input_default = Input()
    default = json.dumps(input_default.__dict__,indent=1)
    print(default) 

else: 
    if args.json or args.min:
        #wow this code is horrible
        if args.json:
            oo = args.json 
        if args.min: 
            oo = args.min 
            
        with open(oo, 'r') as j:
            contents = json.loads(j.read())
    
    input = Input(**contents)
    main(input)