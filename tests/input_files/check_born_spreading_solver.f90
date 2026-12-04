! Fit Born-spreading tables to pseudo-random rows on several grids and write
! the rows, cell edges and factors, for an independent optimality check.
program check_born_solver
  use born_spreading
  implicit none
  integer, parameter :: n=3000
  integer :: i,icase,nu,nv,ipow,k
  integer(kind=8) :: seed
  double precision :: u(n),v(n),b(n),c(n),r
  double precision, allocatable :: values(:)
  integer, parameter :: grids(3,4)=reshape([4,4,1, 8,4,2, 2,16,1, 1,1,1],[3,4])
  seed=987654321_8
  call born_spread_configure(.true.,5,2,1,7)
  open(10,file='solver_cases.txt',status='replace')
  do icase=1,size(grids,2)
     nu=grids(1,icase)
     nv=grids(2,icase)
     ipow=grids(3,icase)
     do i=1,n
        u(i)=uniform()**2
        v(i)=uniform()
        r=uniform()
        b(i)=0.5d0+uniform()
        ! Negative counterterms, larger at small u, with rare rows needing
        ! factors beyond the cap and a few negative Born-like terms.
        c(i)=-b(i)*(0.2d0+3d0*uniform())/(0.1d0+u(i))
        if (r.lt.0.3d0) c(i)=b(i)*uniform()
        if (r.gt.0.97d0) c(i)=-b(i)*1d3
        if (r.gt.0.95d0.and.r.le.0.97d0) b(i)=-b(i)
        if (r.gt.0.93d0.and.r.le.0.95d0) b(i)=0d0
     enddo
     allocate(values(nu*nv))
     values=1d0
     call born_spread_install_table(1,nu,nv,ipow,0,values)
     call born_spread_fit_sector(1,n,u,v,b,c)
     call born_spread_table_values(1,values)
     write(10,*) nu,nv,ipow,n
     do i=1,n
        write(10,'(4(1x,es24.16))') u(i),v(i),b(i),c(i)
     enddo
     do k=1,nu*nv
        write(10,'(1x,es24.16)') values(k)
     enddo
     deallocate(values)
  enddo
  close(10)
  write(*,*) 'PASS solver cases written'
contains
  double precision function uniform()
    seed=mod(16807_8*seed,2147483647_8)
    uniform=dble(seed)/2147483647d0
  end function uniform
end program check_born_solver
