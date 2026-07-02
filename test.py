#!/usr/bin/env python3

#https://www.geeksforgeeks.org/command-line-arguments-in-python/

import sys

# total arguments
n = len(sys.argv)


print("\nArguments passed:", end = " ")
for i in range(1, 2):
    print(sys.argv[i], end = " ")
    
subProgram = sys.argv[1]

print()

argumentList = sys.argv[2:]

def fit(argumentList):
    print(argumentList)
    # Options
    options = "hmo:"    
    # Long options
    long_options = ["Help", "My_file", "Output="]
    
        # checking each argument
    for currentArgument, currentValue in argumentList:

        if currentArgument in ("-h", "--Help"):
            print ("Displaying Help")
            
        elif currentArgument in ("-m", "--My_file"):
            print ("Displaying file_name:", sys.argv[0])
            
        elif currentArgument in ("-o", "--Output"):
            print (("Enabling special output mode (% s)") % (currentValue))
            
    return 0

match subProgram:
    case "fit":
        print('Mapping to fit routine.')
        fit(argumentList)
    case "min":
        print('Mapping to variational routine.')
    case _:
        print('option not recognised')

    
