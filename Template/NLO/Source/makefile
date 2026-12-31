include make_opts

LIBDIR= ../lib/
MCATNLOLIBDIR= ../MCatNLO/lib/
BINDIR= ../bin/
PDFDIR= ./PDF/
CUTTOOLSDIR= ./CutTools/
IREGIDIR= ./IREGI/src/
STDHEPDIR= ./StdHEP/

GENERIC = $(alfas_functions).o rw_routines.o kin_functions.o		\
	  run_printout.o dgauss.o ranmar.o setrun.o derivative.o	\
	  zerox64_cernlib.o timing.o mg5_citation.o impose_frame_rest.o

ifneq ("$(wildcard ./RUNNING)","")
	LINKLIBS += -lrunning
	LIBS += $(LIBDIR)librunning.$(libext) 
endif


.f.o: ; $(FC) $(FFLAGS) -c $*.f
.f90.o: ; $(FC) $(FFLAGS) -c $*.f90

all: $(LIBDIR)libdhelas.a $(LIBDIR)libgeneric.a $(LIBDIR)libpdf.a	\
    $(LIBDIR)libgammaUPC.a $(LIBDIR)libmodel.a $(LIBDIR)libcernlib.a \
    $(LIBDIR)libfjcore.a param_card.inc $(LIBS) born_support
	rm -f PDF/*.o

.PHONY: born_support
born_support: param_card.inc
	if [ -f BornSupport/providers.mk ]; then $(MAKE) -C BornSupport; fi


$(LIBDIR)librunning.$(libext): RUNNING
	rm -f $(LIBDIR)librunning.a
	cd RUNNING; make

# Flavor-aware ALOHA routines USE MODEL_OBJECT for FLV_COUPLING. Build the
# model module before compiling DHELAS; ordinary ungrouped models also follow
# this dependency without changing their generated code.
$(LIBDIR)libdhelas.a: DHELAS $(LIBDIR)libmodel.a
	rm -f $(LIBDIR)libdhelas.a
	cd DHELAS; make
	if [ -f DHELAS/aloha_object.mod ]; then cp -f DHELAS/aloha_object.mod $(LIBDIR); fi

$(LIBDIR)libgeneric.a: $(GENERIC)
	rm -f $(LIBDIR)libgeneric.a
	ar cru libgeneric.a $(GENERIC) extra_weights.o
	ranlib libgeneric.a
	mv libgeneric.a $(LIBDIR)
	cp -f extra_weights.mod $(LIBDIR)
	rm -f $(alfas_functions).o 

setrun.o: run_card.inc extra_weights.o
	$(FC) $(FFLAGS) -c -o setrun.o setrun.f

timing.o: timing_variables.inc

$(LIBDIR)libpdf.a: PDF
	rm -f $(LIBDIR)libpdf.a
	cd PDF; make	

# gamma-UPC pdlabels (edff, chff, edpf, edf1n2n, ...) all start with ed or ch,
# a prefix no other pdlabel uses (checked in tests/unit_tests/various/test_gamma_upc.py)
ifneq (,$(filter ed% ch%, $(pdlabel)))
$(LIBDIR)libgammaUPC.$(libext): PDF/gammaUPC
	cd PDF/gammaUPC; make ; cd ../../
else
$(LIBDIR)libgammaUPC.$(libext): PDF/gammaUPC
	cd PDF/gammaUPC; make -f makefile_dummy; cd ../../
endif

$(LIBDIR)libcernlib.a: CERNLIB
	rm -f $(LIBDIR)libcernlib.a
	cd CERNLIB; make	

# fjcore and its MadFKS interface, linked by the P* directories without
# fastjet-config (see SubProcesses/makefile_fks_dir)
$(LIBDIR)libfjcore.a: FJCORE
	cd FJCORE; make

$(LIBDIR)libmodel.a: MODEL param_card.inc
	rm -f $(LIBDIR)libmodel.a
	cd MODEL; make
	if [ -f MODEL/model_object.mod ]; then cp -f MODEL/model_object.mod $(LIBDIR); fi

run_card.inc: ../Cards/run_card.dat
	../bin/aMCatNLO --allow-stdin treatcards run

param_card.inc: ../Cards/param_card.dat
	../bin/aMCatNLO --allow-stdin treatcards param

CutTools: $(LIBDIR)libcts.a
libcuttools: $(LIBDIR)libcts.a

IREGI: $(LIBDIR)libiregi.a
libiregi: $(LIBDIR)libiregi.a

$(LIBDIR)libcts.a: $(CUTTOOLSDIR)
	cd $(CUTTOOLSDIR); make
	ln -sf ../Source/$(CUTTOOLSDIR)includects/libcts.a $(LIBDIR)libcts.a
	ln -sf ../Source/$(CUTTOOLSDIR)includects/mpmodule.mod $(LIBDIR)mpmodule.mod

$(LIBDIR)libiregi.a: $(IREGIDIR)
	cd $(IREGIDIR); make
	ln -sf ../Source/$(IREGIDIR)libiregi.a $(LIBDIR)libiregi.a

StdHEP: $(MCATNLOLIBDIR)libstdhep.a  

$(MCATNLOLIBDIR)libstdhep.a: $(STDHEPDIR)
	cd $(STDHEPDIR); make all
	ln -sf ../../Source/StdHEP/lib/libstdhep.a $(MCATNLOLIBDIR)libstdhep.a
	ln -sf ../../Source/StdHEP/lib/libFmcfio.a $(MCATNLOLIBDIR)libFmcfio.a

clean4pdf:
	rm -f ../lib/libpdf.a
	rm -f ../lib/libgeneric.a
	rm -f ../lib/libgammaUPC.a

cleanCT:
	if [ -d "$(CUTTOOLSDIR)" ]; then $(MAKE) -C "$(CUTTOOLSDIR)" clean; fi

cleanIR:
	if [ -d "$(IREGIDIR)" ]; then $(MAKE) -C "$(IREGIDIR)" clean; fi

cleanStdHEP:
	if [ -d "$(STDHEPDIR)" ]; then $(MAKE) -C "$(STDHEPDIR)" clean; fi

libmodel: $(LIBDIR)libmodel.a

libdhelas: $(LIBDIR)libdhelas.a

clean:
	if [ -f BornSupport/providers.mk ]; then $(MAKE) -C BornSupport clean; fi
	rm -f *.o
	rm -f param_card.inc run_card.inc
	if [ -d "MODEL" ]; then $(MAKE) -C "MODEL" clean; fi
	if [ -d "CERNLIB" ]; then $(MAKE) -C "CERNLIB" clean; fi
	if [ -d "FJCORE" ]; then $(MAKE) -C "FJCORE" clean; fi
	if [ -d "PDF" ]; then $(MAKE) -C "PDF" clean; fi
	if [ -d "PDF/gammaUPC" ]; then $(MAKE) -C "PDF/gammaUPC" clean; fi
	if [ -d "DHELAS" ]; then $(MAKE) -C "DHELAS" clean; fi
	if [ -d "$(CUTTOOLSDIR)" ]; then $(MAKE) -C "$(CUTTOOLSDIR)" clean; fi
	if [ -d "$(IREGIDIR)" ]; then $(MAKE) -C "$(IREGIDIR)" clean; fi
	if [ -d "$(STDHEPDIR)" ]; then $(MAKE) -C "$(STDHEPDIR)" clean; fi
