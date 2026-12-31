c The provider (fks_provider.f) of an output with the virtual of MadLoop,
c which evaluates one point after the other: no first pass that records the
c calls (fks_provider_virtual.f).
      subroutine provider_virtual_recording(on,recording)
      implicit none
      logical on,recording
      recording=.false.
      end
