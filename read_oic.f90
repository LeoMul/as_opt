!make : f2py -c read_oic.f90 -m read_oic
subroutine read_oic(fname, nskip, nrows, lv, energies, gweight, ebind, e1, ierr)
    implicit none
    character(len=*), intent(in)  :: fname
    integer,          intent(in)  :: nskip      ! lines to skip (num_csf_in_as + 7)
    integer,          intent(in)  :: nrows      ! rows to read  (num_levels_in_as)
    integer,          intent(out) :: lv(nrows)       ! 2nd integer column (loadtxt col 1)
    real(8),          intent(out) :: energies(nrows) ! (EK-E1)/RY, F15.6 column (loadtxt col 7)
    integer,          intent(out) :: gweight(nrows)  ! statistical weight 2J+1
    real(8),          intent(out) :: ebind(nrows)    ! total (binding) energy E1 + (EK-E1), Ry
    real(8),          intent(out) :: e1              ! ground-level energy E1/RY from header
    integer,          intent(out) :: ierr       ! 0 = ok, otherwise iostat / -1 = open failure
                                                ! -2 = E1/RY= not found in skipped header

    integer :: u, i, ios, ipos
    integer :: i1, i2, i3, i4, i5, i6, i7, i9
    real(8) :: e
    logical :: found_e1
    character(len=512) :: line

    ierr = 0
    e1 = 0.0d0
    found_e1 = .false.

    open(newunit=u, file=trim(fname), status='old', action='read', &
         form='formatted', iostat=ios)
    if (ios /= 0) then
        ierr = -1
        return
    end if

    ! Skip header lines, picking up E1/RY= from the NLEVEL line on the way
    do i = 1, nskip
        read(u, '(A)', iostat=ios) line
        if (ios /= 0) then
            ierr = ios
            close(u)
            return
        end if
        if (.not. found_e1) then
            ipos = index(line, 'E1/RY=')
            if (ipos > 0) then
                read(line(ipos+6:), *, iostat=ios) e1
                if (ios == 0) found_e1 = .true.
            end if
        end if
    end do

    if (.not. found_e1) then
        ierr = -2
        close(u)
        return
    end if

    do i = 1, nrows
        read(u, 10240, iostat=ios) i1, i2, i3, i4, i5, i6, i7, e, i9
        if (ios /= 0) then
            ierr = ios
            close(u)
            return
        end if
        lv(i)       = i2
        energies(i) = e
        gweight(i)  = i6 + 1        ! column 6 is 2J
        ebind(i)    = e1 + e
    end do

    close(u)

10240 format(7I5, F15.6, I10)
end subroutine read_oic