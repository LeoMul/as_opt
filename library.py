import numpy as np 
import os 
import scipy as scipy 

tolerance = 2e-2

class Input:
    def __init__(self,
                 path_to_nist_data = '',
                 total_lam = 6,
                 orbital_indices_to_be_optimized = [0,1,2],
                 starting_point_lamda=[1,1,1],
                 remaining_lambda=[1,1,1],
                 old_das = '',
                 ic = False,
                 num_levels_in_as = 1,
                 num_csf_in_as = 1
                 ):
        
        self.path_to_nist_data = path_to_nist_data
        self.total_lam = total_lam
        self.orbital_indices_to_be_optimized = orbital_indices_to_be_optimized
        self.starting_point_lamda = starting_point_lamda
        self.remaining_lambda = remaining_lambda
        self.old_das = old_das
        self.ic = ic
        self.num_levels_in_as = num_levels_in_as
        self.num_csf_in_as = num_csf_in_as

class autostructure_opt:
    def __init__(self,
                 path_to_nist_data,
                 total_lam,
                 orbital_indices_to_be_optimized,
                 starting_point_lamda,
                 remaining_lambda,
                 old_das,
                 ic,
                 num_levels_in_as,
                 num_csf_in_as
                 ):
        nist = np.loadtxt(path_to_nist_data)
        
        try:
            self.nist_data_energies = nist[:,0]
            self.nist_data_lv       = nist[:,1]
        except:
            print('nist vector is probably of length 1 - make this better in future')
            self.nist_data_energies = np.array([nist[0]])
            self.nist_data_lv       = np.array([nist[1]])

        
        self.total_lam = total_lam
        self.orbital_indices_to_be_optimized = orbital_indices_to_be_optimized
        self.starting_point_lamda = starting_point_lamda
        self.lambda_array = []
        self.remaining_lambda = remaining_lambda
        self.energies = []
        self.lv = []
        self.chisq = 0.0
        self.old_chisq = np.inf
        self.ic = ic
        self.num_levels_in_as = num_levels_in_as
        self.num_csf_in_as = num_csf_in_as
        
        self.initial_run = True

        old_das = open(old_das,'r')
        old_das_lines = old_das.readlines()
        old_das.close()

        self.das_lines = old_das_lines


    def write_das(self,lambda_array):
        f = open('das_test','w')

        for line in self.das_lines:
            if line.split()[0] == '&SMINIM':
                break
            f.write(line)

        f.write(' &SRADCON MENG=-5  EMIN=0 EMAX=3 &END\n')
        f.write(line)
        lambda_string = ''
        counter = 0
        second_counter = 0

        lambda_string = '{:10.8f}  \n'
        for ii in range(0,len(lambda_array)+len(self.remaining_lambda)):
            #print(ii)
            if ii in self.orbital_indices_to_be_optimized:
                #print(ii,'hello')

                f.write(lambda_string.format(lambda_array[counter]))
                counter += 1
            else:
                #lambda_string = str(self.remaining_lambda[second_counter]) +'\n'
                if len(self.remaining_lambda) > 0:
                    f.write(lambda_string.format(self.remaining_lambda[second_counter]))
                    second_counter += 1

        f.write('&SRADWIN &END\n')
        f.close()

    def runAutostructure(self,lambda_array):
        self.write_das(lambda_array)
        os.system('~/autostructureFork/numElecRadalOverride/asdeck30_lap_nelechack_cont.x  < das_test &> aserr')

    def getLevels(self):
        self.lv,self.energies,self.gweight,self.ebind,self.e1  = self.read_oic_for_energies_and_lv()
        #print(self.ebind,self.e1)



    #def run_autostructure_get_energies(self,lambda_array):
    #    self.write_das(lambda_array)
    #    os.system('autostructure < das_test')
    #    self.lv,self.energies = self.read_oic_for_energies_and_lv()
    #    self.getBindingEnergy()
    #    #print(self.lv)
    
    def costFunctionBinding(self,lambda_array):
        self.runAutostructure(lambda_array)
        self.getBindingEnergy()
        return self.bindingEnergy


    def cost_function(self,lambda_array):
        print(30*'-')

        print('Cost iter: ')
        #this allows for the stopping of the script
        #by keyboard interrupt.
        status = os.system('sleep 1')
        if status == 2:
            raise KeyboardInterrupt
        
        self.runAutostructure(lambda_array)
        self.getLevels()
        self.getBindingEnergy()
        if self.initial_run:
            self.initial_binding_energy = self.bindingEnergy
            print( len(self.ebind), len(self.gweight))
            self.initial_average_energy = np.average(self.ebind,weights=self.gweight)
            print(self.initial_average_energy)
        num = len(self.nist_data_energies)
                
        chisq = np.zeros(num)

        #this is very ugly
        #might save some time on doing a sort and then binary search? 
        #the code is still mostly limited by the diagonalisation in autostructure
        #but.. if this was sped up by say mpi.. this would become the bottleneck.
        #to be thought about. L.
        print('Levels differencing: ')
        print(self.nist_data_lv)
        for (index,lv) in enumerate(self.nist_data_lv):
            weight = 1.0 
            #print(index,lv)
            if (self.nist_data_energies[index] == 0.000):
                weight = 1e6
                #print(weight)
            #print('nist',lv)
            for (as_index,lv_as) in enumerate(self.lv):
                #print('as',lv_as,as_index,self.energies[as_index])
                if int(lv_as) == int(lv):
                    chisq[index] = (self.nist_data_energies[index] - self.energies[as_index])*weight
                    #print('hello',self.energies[as_index])

                    #if (self.nist_data_energies[index] != 0):
                    #    chisq[index] /= self.nist_data_energies[index]
                    print('{:5} {:10.8f} {:5} {:10.8f}'.format(lv_as,self.energies[as_index],lv,self.nist_data_energies[index]))
        self.avE = np.average(self.ebind,weights=self.gweight)

        print(" New bind, old bind:")
        print('{:10.8f} {:10.8f}'.format(self.bindingEnergy,self.initial_binding_energy))
        print(" New AL, old AL:")
        print('{:10.8f} {:10.8f}'.format(self.avE,self.initial_average_energy))
        chisq = np.power(chisq,2)
        #print(chisq)
        chisq = np.sum (chisq )
        print('Level ChiSQ: {:14.8e}'.format(chisq))
        
        bindchisq = self.bindingEnergy/np.abs(self.initial_binding_energy)
        print('Bind  ChiSQ: {:14.8e}'.format(bindchisq))
        tracechisq = self.avE /np.abs(self.initial_average_energy)
        print('Trace  ChiSQ: {:14.8e}'.format(tracechisq))


        chisq =  chisq + bindchisq + tracechisq
        chisq = tracechisq
        print('Total ChiSQ: {:14.8e}'.format(chisq))

        self.chisq = chisq
        self.lambda_array = lambda_array
        
        print(chisq)
        #import sys
        #if (self.chisq < tolerance):
        #    sys.exit()
        if self.initial_run:
            print('setting initial data')
            self.initial_data = [self.chisq, self.energies, self.bindingEnergy]
        self.old_chisq = chisq
        
        self.initial_run = False 
        
        return chisq
    


    def read_oic_for_energies_and_lv(self):
        from read_oic import read_oic

        lv, energies, gweight, ebind, e1, ierr = read_oic('oic',
                                      self.num_csf_in_as + 7,
                                      self.num_levels_in_as)
        #print('hello',lv, energies)
        if ierr != 0:
            raise IOError(f"read_oic failed with ierr={ierr}")
        return lv, energies, gweight, ebind, e1

#    def read_oic_for_energies_and_lv(self):
#
#        #this is ugly, however it is fast.
#        #given this function is called at every 
#        #optimization iteration, I am willing to
#        #sacrifice some beauty here.
#
#    #format string in as for oic output is
#    #10240 FORMAT(7I5,F15.6,I10)
#    #for this routine i modified it to: 
#    #10240 FORMAT(7(I5,1X),F15.6,I10)
#    #better solution is a fortran format read using the 
#    #fortranformat package.
#        
#        levels_lv = np.loadtxt('oic',
#                               skiprows=self.num_csf_in_as+7,
#                               max_rows=self.num_levels_in_as,
#                               usecols =(1,7)
#                               )
#        #print(self.num_csf_in_as)
#        lv = levels_lv[:,0]
#        energies = levels_lv[:,1]
#        #print(energies)
#        #print(energies)
#        return lv,energies

    def getBindingEnergy(self):
        #this is not particularly good coding
        #the binding is also not always there if there are other sized systems./
            
        #this allows for the stopping of the script
        #by keyboard interrupt.
        status = os.system('sleep 1')
        if status == 2:
            raise KeyboardInterrupt
        
        #os.system('tail -n 1 LEVELS > bind.dat')
        os.system('grep "E1/RY=" oic > bind.dat')
        #data = np.loadtxt('bind.dat')
        ff = open('bind.dat','r')
        xx = float(ff.readline().split()[-1])
        ff.close()
        self.bindingEnergy = xx
        #print(self.bindingEnergy)



    



def get_energies(ic):
    if ic:
        terms_data = np.loadtxt('LEVELS',skiprows=1)
        terms_data_energies = terms_data [:,6]
    else:
        terms_data = np.loadtxt('TERMS',skiprows=1)
        terms_data_energies = terms_data [:,5]
    #print(terms_data_energies)
    return terms_data_energies[0:-1]

def as_run_get_energies(lambda_array,old_das_lines,orbital_indices_to_be_optimized,remaining_lambda_parameters):
    write_das(lambda_array,old_das_lines,orbital_indices_to_be_optimized,remaining_lambda_parameters)
    #print('running as')
    os.system('~/autostructureFork/numElecRadalOverride/asdeck30_lap_nelechack_cont.x  < das_test')
    energies = get_energies()
    return energies

def chisq(energies,nist_data):

    num = len(nist_data)
    weights = np.ones(num)
    #weights[0] = 10000
    for ii in range(0,len(nist_data)):
        print(nist_data[ii,0])
        if nist_data[ii,0] == 0.0:
            weights[ii] = 1e8
            print(ii)
    return np.sum ( np.power((energies[0:num] - nist_data[:])*weights,2))

def min(lambda_array,nist_data,old_das_lines,orbital_indices_to_be_optimized,remaining_lambda_parameters):
    energies = as_run_get_energies(lambda_array,old_das_lines,orbital_indices_to_be_optimized,remaining_lambda_parameters)
    #print(energies)
    chi = chisq(energies,nist_data)
    #print(chi)
    #print(lambda_array,chi)
    return chi




def write_das(  
              lambda_array,
              old_das_lines,
              orbital_indices_to_be_optimized,
              remaining_lambda_parameters
              ):
    



    f = open('das_test','w')

    for line in old_das_lines:
        f.write(line)
        if line.split()[0] == '&SMINIM':
            break

    lambda_string = ''
    counter = 0
    second_counter = 0

    for ii in range(0,len(lambda_array)+len(remaining_lambda_parameters)):
        if ii in orbital_indices_to_be_optimized:
            lambda_string += str(lambda_array[counter]) +' '
            counter += 1
        else:
            lambda_string += str(remaining_lambda_parameters[second_counter]) +' '
            second_counter += 1
    
    lambda_string += '\n'

    f.write(lambda_string)

    f.close()


def optimize(x0,
             nist_data,
             base_das,
             orbital_indices_to_be_optimized,
             remaining_lambda_parameters
             ):
    
    old_das = open(base_das,'r')
    old_das_lines = old_das.readlines()
    old_das.close()

    x = scipy.optimize.minimize(min,
                                x0, 
                                options={'eps':0.01},
                                args=(nist_data,old_das_lines,
                                      orbital_indices_to_be_optimized,
                                      remaining_lambda_parameters), 
                                method = 'Nelder-Mead')

    #print(x)

    return x

def save_das():
    import datetime
    import os  
    now = datetime.datetime.now()
    now = str(now).replace(' ','')
    os.system('cp das_test das_{}{}'.format('autoOptDas',now))

    
    return 0