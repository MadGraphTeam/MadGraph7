//==========================================================================
// Class member functions for calculating the matrix elements for
%(process_lines)s

//--------------------------------------------------------------------------
// Initialize process. 
  
void CPPProcess::initProc(string param_card_name) {
// Set parameters that stay fixed during run
    SLHAReader slha(param_card_name);
    model_pars = std::make_shared<Parameters_%(model_name)s>();
    Parameters_%(model_name)s& pars = *model_pars;
    pars.resetParameterOverrides();
    pars.setIndependentParameters(slha);
    pars.setIndependentCouplings();
    pars.setDependentParameters();
    pars.setDependentCouplings();
    mME.clear();
    %(initProc_lines)s
} 

//--------------------------------------------------------------------------
// Evaluate |M|^2 for each subprocess

%(all_sigmaKin)s
