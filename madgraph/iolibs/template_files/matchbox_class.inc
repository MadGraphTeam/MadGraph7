# 1 "/Users/omatt/Downloads/cpp_process_class.inc"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/Users/omatt/Downloads/cpp_process_class.inc"
#include <memory>

//==========================================================================
// A class for calculating the matrix elements for
%(process_lines)s
//--------------------------------------------------------------------------

class CPPProcess
{
public:

  // Constructor.
  CPPProcess() {}

  // Initialize process. 
  virtual void initProc(string param_card_name); 

  // Get and set momenta for matrix element evaluation
  void setMomenta(vector<double*>& momenta){p = momenta;}

  // Get amplitude for one colorflow
  std::complex<double> get_jamp(int T);
  
  // Info on number of colorflows
  int NCol();

  // Info on color  
  int colorstring(int i,int j); 

  // Constants for array limits
  static const int ninitial = %(ninitial)d;
  static const int nexternal = %(nexternal)d;
  static const int nprocesses = %(nprocesses)d;
  
  // for Matchbox public functions to calculate the matrix element for all subprocesses
  // flavor[i] is the position, starting from 0, of the particle of leg i in the
  // group of flavors merged in the process (merged_particles of the model),
  // 0 for a leg which is not merged.
  %(all_sigma_kin_definitions)s
  std::complex<double> amp[%(namp)d];

   private:

  // The model parameters, created by initProc. The coupling tables of the
  // merged flavors point to couplings of the same object: the copies of a
  // process share it (a copy of the object would point to the original).
  std::shared_ptr<Parameters_%(model_name)s> model_pars;

  // vector with external particle masses
  vector<double> mME;

  // vector with momenta (to be changed each event)
  vector<double*> p;

  // Color flows, used when selecting color
  std::complex<double> jamp[%(ncolor)d];

};
