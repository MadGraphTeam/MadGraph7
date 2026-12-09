include makefile
pw_fd3_driver: pw_fd3_driver.o $(PROCESS) $(LIBS)
	$(FC) $(FFLAGS) -o pw_fd3_driver pw_fd3_driver.o $(PROCESS) $(LINKLIBS) $(RPATH_LIBS)
