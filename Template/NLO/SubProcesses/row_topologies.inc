! The flavour rows of a grouped output share the diagrams of a directory,
! in which a propagator can carry the code of a merged particle. For each
! FKS configuration (one physical row) this keeps
!   uborn_prop: the codes of the physical propagators of its underlying
!      Born (those of the real are SPROP/TPRID in /c_configurations/);
!   vanishing, uborn_vanishing: the configurations (diagrams) of the real
!      and of the underlying Born that vanish for the row.
! read_configs_and_props_info fills it (U and V lines). An output without
! grouped rows has none of these lines: all zero and .false.
      integer uborn_prop(-max_branch:-1,lmaxconfigs,fks_configs)
      logical vanishing(lmaxconfigs,fks_configs)
      logical uborn_vanishing(lmaxconfigs,fks_configs)
      common/c_row_topologies/uborn_prop,vanishing,uborn_vanishing
