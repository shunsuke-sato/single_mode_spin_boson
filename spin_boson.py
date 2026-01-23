from matplotlib import pyplot as plt
import numpy as np


DELTA_GAP = 1.0
MASS_HO = 1.0
OMEGA_HO = DELTA_GAP
GAMMA_COUPLE = 0.1
C_COUPLE = GAMMA_COUPLE*np.sqrt(2.0*MASS_HO*OMEGA_HO)


BETA_HO = 1.0/(OMEGA_HO*1e-6)


SIGMA_P = 2.0*np.tanh(BETA_HO*OMEGA_HO/2.0)/(MASS_HO*OMEGA_HO)
SIGMA_P = 1.0/np.sqrt(SIGMA_P)
SIGMA_X = SIGMA_P/(MASS_HO*OMEGA_HO)

rng = np.random.default_rng(1234)

print("SIGMA_X=",SIGMA_X)
print("SIGMA_P=",SIGMA_P)
# map
# (0,0) -> 0
# (1,0) -> 1
# (0,1) -> 2
# (1,1) -> 3

def calc_kernels(nt, dt, ntraj):
    
    k1 = np.zeros((nt, 4, 4), dtype=complex)
    k3 = np.zeros((nt, 4, 4), dtype=complex)

    for itraj in range(ntraj):
        x_ini, p_ini = set_ho_initial_condition()

#        zfact0 = x_ini + 0.5*1j*(-p_ini/SIGMA_P**2) # Probably, there is a typo in the original paper Eq. (A1)
        zfact0 = x_ini - 0.5*1j*(-p_ini/SIGMA_P**2)
        psi = np.zeros(2, dtype=complex)

# (0,0) -> 0
        psi = np.zeros(2, dtype=complex)
        psi[0] = 1.0
        psi[1] = 0.0
        xt = x_ini
        pt = p_ini
        for it in range(nt):


            k1[it, 0, 0] += (1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0

            k1[it, 1, 0] += (-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0

            k1[it, 2, 0] += (1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0 \
                           +(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0

            k1[it, 3, 0] += (-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0 \
                           +(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0


            k3[it, 0, 0] += (1)*C_COUPLE*np.conj(psi[0])*psi[0]*np.conj(zfact0) \
                           -(1)*C_COUPLE*np.conj(psi[0])*psi[0]*zfact0
            k3[it, 1, 0] += (1)*C_COUPLE*np.conj(psi[0])*psi[1]*np.conj(zfact0) \
                           -(1)*C_COUPLE*np.conj(psi[0])*psi[1]*zfact0
            k3[it, 2, 0] += (1)*C_COUPLE*np.conj(psi[1])*psi[0]*np.conj(zfact0) \
                           -(1)*C_COUPLE*np.conj(psi[1])*psi[0]*zfact0
            k3[it, 3, 0] += (1)*C_COUPLE*np.conj(psi[1])*psi[1]*np.conj(zfact0) \
                           -(1)*C_COUPLE*np.conj(psi[1])*psi[1]*zfact0

            psi, xt, pt = dt_evolve(dt, psi, xt, pt)

# (1,1) -> 3
        psi = np.zeros(2, dtype=complex)
        psi[0] = 0.0
        psi[1] = 1.0
        xt = x_ini
        pt = p_ini
        for it in range(nt):


            k1[it, 0, 3] += (-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0 \
                           +(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0

            k1[it, 1, 3] += (1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0 \
                           +(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0

            k1[it, 2, 3] += (-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0

            k1[it, 3, 3] += (1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0


            k3[it, 0, 3] += (-1)*C_COUPLE*np.conj(psi[0])*psi[0]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[0])*psi[0]*zfact0
            k3[it, 1, 3] += (-1)*C_COUPLE*np.conj(psi[0])*psi[1]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[0])*psi[1]*zfact0
            k3[it, 2, 3] += (-1)*C_COUPLE*np.conj(psi[1])*psi[0]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[1])*psi[0]*zfact0
            k3[it, 3, 3] += (-1)*C_COUPLE*np.conj(psi[1])*psi[1]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[1])*psi[1]*zfact0

            psi, xt, pt = dt_evolve(dt, psi, xt, pt)


# (1,0) -> 1
# (0,1) -> 2

        phi_phase = rng.random() * 2 * np.pi

        zweight = np.exp(-1j*phi_phase)*2
        zweight_c = np.exp(1j*phi_phase)*2

        psi = np.zeros(2, dtype=complex)
        psi[0] = 1.0/np.sqrt(2.0)
        psi[1] = np.exp(1j*phi_phase)/np.sqrt(2.0)
        xt = x_ini
        pt = p_ini
        for it in range(nt):

# (1,0) -> 1
# a=0, a'=0, b=1, b'=0
            k1[it, 0, 1] += ((-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                            -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0 \
                            +(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0)*zweight

# a=1, a'=0, b=1, b'=0
            k1[it, 1, 1] += ((1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                            -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                            -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0 \
                            +(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0)*zweight

# a=0, a'=1, b=1, b'=0
            k1[it, 2, 1] += ((-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0 \
                            +(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0)*zweight

# a=1, a'=1, b=1, b'=0
            k1[it, 3, 1] += ((1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                            -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0 \
                            +(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0)*zweight

# a=0, a'=0, b=1, b'=0
            k3[it, 0, 1] += ((-1)*C_COUPLE*np.conj(psi[0])*psi[0]*np.conj(zfact0) \
                             -(1)*C_COUPLE*np.conj(psi[0])*psi[0]*zfact0)*zweight
# a=1, a'=0, b=1, b'=0
            k3[it, 1, 1] += ((-1)*C_COUPLE*np.conj(psi[0])*psi[1]*np.conj(zfact0) \
                            -(1)*C_COUPLE*np.conj(psi[0])*psi[1]*zfact0)*zweight
# a=0, a'=1, b=1, b'=0
            k3[it, 2, 1] += ((-1)*C_COUPLE*np.conj(psi[1])*psi[0]*np.conj(zfact0) \
                            -(1)*C_COUPLE*np.conj(psi[1])*psi[0]*zfact0)*zweight
# a=1, a'=1, b=1, b'=0
            k3[it, 3, 1] += ((-1)*C_COUPLE*np.conj(psi[1])*psi[1]*np.conj(zfact0) \
                            -(1)*C_COUPLE*np.conj(psi[1])*psi[1]*zfact0)*zweight

# (0,1) -> 2
# a=0, a'=0, b=0, b'=1
            k1[it, 0, 2] += ((1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*np.conj(zfact0) \
                            -(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0 \
                            +(-1)*C_COUPLE**2*np.conj(psi[0])*psi[0]*xt*zfact0)*zweight_c

# a=1, a'=0, b=0, b'=1
            k1[it, 1, 2] += ((-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*np.conj(zfact0) \
                            -(1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0 \
                            +(-1)*C_COUPLE**2*np.conj(psi[0])*psi[1]*xt*zfact0)*zweight_c

# a=0, a'=1, b=0, b'=1
            k1[it, 2, 2] += ((1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[1])*psi[0]*xt*zfact0)*zweight_c

# a=1, a'=1, b=0, b'=1
            k1[it, 3, 2] += ((-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(-1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*np.conj(zfact0) \
                           -(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0 \
                           +(1)*C_COUPLE**2*np.conj(psi[1])*psi[1]*xt*zfact0)*zweight_c


# a=0, a'=0, b=0, b'=1
            k3[it, 0, 2] += ((1)*C_COUPLE*np.conj(psi[0])*psi[0]*np.conj(zfact0) \
                            -(-1)*C_COUPLE*np.conj(psi[0])*psi[0]*zfact0)*zweight_c
            k3[it, 1, 2] += ((1)*C_COUPLE*np.conj(psi[0])*psi[1]*np.conj(zfact0) \
                           - (-1)*C_COUPLE*np.conj(psi[0])*psi[1]*zfact0)*zweight_c
            k3[it, 2, 2] += ((1)*C_COUPLE*np.conj(psi[1])*psi[0]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[1])*psi[0]*zfact0)*zweight_c
            k3[it, 3, 2] += ((1)*C_COUPLE*np.conj(psi[1])*psi[1]*np.conj(zfact0) \
                           -(-1)*C_COUPLE*np.conj(psi[1])*psi[1]*zfact0)*zweight_c


            psi, xt, pt = dt_evolve(dt, psi, xt, pt)


    k1 = k1/ntraj
    k3 = k3/ntraj

    return k1, k3

def dt_evolve(dt, psi, xt, pt):

#    return psi, xt, pt # debug
    k_ho = MASS_HO*OMEGA_HO**2

# predictor-corrector
# prediction step

    ham = np.zeros((2,2))
    ham[0,0] = C_COUPLE*xt
    ham[0,1] = 0.5*DELTA_GAP
    ham[1,0] = 0.5*DELTA_GAP
    ham[1,1] = -C_COUPLE*xt
        
    force = -k_ho*xt - C_COUPLE*(np.abs(psi[0])**2-np.abs(psi[1])**2)

    xt_pred = xt + 0.5*dt*pt/MASS_HO
    pt_pred = pt + 0.5*dt*force
    psi_pred = dt_evolve_psi(psi, dt*0.5, ham)

# correction step
    ham[0,0] = C_COUPLE*xt_pred
    ham[0,1] = 0.5*DELTA_GAP
    ham[1,0] = 0.5*DELTA_GAP
    ham[1,1] = -C_COUPLE*xt_pred

        
    force = -k_ho*xt_pred - C_COUPLE*(np.abs(psi_pred[0])**2-np.abs(psi_pred[1])**2)

    xt = xt + dt*pt_pred/MASS_HO
    pt = pt + dt*force
    psi = dt_evolve_psi(psi, dt, ham)

    return psi, xt, pt

def dt_evolve_psi(psi, dt, ham):
# CN approach

    zu1 = np.identity(2) -1j*dt*0.5*ham

    zu2 = np.identity(2) +1j*dt*0.5*ham

    zu2_i = np.zeros((2, 2), dtype=complex)

    zu2_i[0,0] = zu2[1,1]
    zu2_i[0,1] = -zu2[0,1]
    zu2_i[1,0] = -zu2[1,0]
    zu2_i[1,1] = zu2[0,0]
    det_mat = zu2[0,0]*zu2[1,1]-zu2[0,1]*zu2[1,0]
    zu2_i = zu2_i/det_mat


    psi_t = zu1 @ psi
    psi_t = zu2_i @ psi_t

    return psi_t


def set_ho_initial_condition():

    x_ini = rng.normal(0.0, SIGMA_X)
    p_ini = rng.normal(0.0, SIGMA_P)
    return x_ini, p_ini

def refine_full_kernel(nt, dt, k1, k3):

    nscf_kernel = 20

    k2_t = k3.copy()
    for iscf in range(nscf_kernel):
        print("iscf=",iscf)
        k2 = k3.copy()
        k2_t[0,:,:] = 0.5*k2_t[0,:,:]
        k3_t = k3.copy()
        k3_t[0,:,:] = 0.5*k3_t[0,:,:]

        for it1 in range(1,nt):
            zk_tmp = np.zeros((4, 4), dtype=complex)

            for it2 in range(0,it1+1):
                for ia1 in range(4):
                    for ia2 in range(4):
                        zk_tmp[ia1,ia2] += k3_t[it1-it2,ia1,0]*k2_t[it2,0,ia2] \
                                          +k3_t[it1-it2,ia1,1]*k2_t[it2,1,ia2] \
                                          +k3_t[it1-it2,ia1,2]*k2_t[it2,2,ia2] \
                                          +k3_t[it1-it2,ia1,3]*k2_t[it2,3,ia2]

            zk_tmp = zk_tmp*dt
            k2[it1,:,:] += 1j*zk_tmp

        k2_t = k2.copy()

    k1_t = k1.copy()
    k1_t[0,:,:] = 0.5*k1_t[0,:,:]
    k2_t = k2.copy()
    k2_t[0,:,:] = 0.5*k2_t[0,:,:]

    k_full = k1.copy()
    for it1 in range(1,nt):

        zk_tmp = np.zeros((4, 4), dtype=complex)
        for it2 in range(0,it1+1):
            for ia1 in range(4):
                for ia2 in range(4):
                    zk_tmp[ia1,ia2] += k1_t[it1-it2,ia1,0]*k2_t[it2,0,ia2] \
                                      +k1_t[it1-it2,ia1,1]*k2_t[it2,1,ia2] \
                                      +k1_t[it1-it2,ia1,2]*k2_t[it2,2,ia2] \
                                      +k1_t[it1-it2,ia1,3]*k2_t[it2,3,ia2]

        zk_tmp = zk_tmp*dt
        k_full[it1,:,:] += 1j*zk_tmp

    return k_full


def calc_GQME_dynamics(nt, dt, k_full):

    tt = np.zeros(nt-1)
    Szt = np.zeros(nt-1)

    zrho = np.zeros((2,2), dtype=complex)
    zrho_t_vec = np.zeros((nt+1, 4), dtype=complex)


    zrho[0,0] = 1.0
    it = 0
# map 
    zrho_t_vec[it, 0] = zrho[0,0]
    zrho_t_vec[it, 1] = zrho[1,0]
    zrho_t_vec[it, 2] = zrho[0,1]
    zrho_t_vec[it, 3] = zrho[1,1]
    zrho_t_vec[it, :] = zrho_t_vec[it, :]*0.5 # for trapezoidal rule
    k_full[0,:,:] = k_full[0,:,:]*0.5  # for trapezoidal rule

    for it in range(nt-1):

        tt[it] = dt*it
        Szt[it] = calc_Szt(zrho)


# dt evolve
        zu = np.zeros((2,2), dtype=complex)
        zu[0,0] = np.cos(0.5*DELTA_GAP*dt)
        zu[1,0] = -1j*np.sin(0.5*DELTA_GAP*dt)
        zu[0,1] = -1j*np.sin(0.5*DELTA_GAP*dt)
        zu[1,1] = np.cos(0.5*DELTA_GAP*dt)

        zu_dg = np.zeros((2,2), dtype=complex)
        zu_dg[0,0] = np.cos(0.5*DELTA_GAP*dt)
        zu_dg[1,0] = 1j*np.sin(0.5*DELTA_GAP*dt)
        zu_dg[0,1] = 1j*np.sin(0.5*DELTA_GAP*dt)
        zu_dg[1,1] = np.cos(0.5*DELTA_GAP*dt)

        zrho_t = (zu @ zrho) @ zu_dg
        zrho = zrho_t.copy()

# temporal map
        zrho_t_vec[it+1, 0] = zrho[0,0]
        zrho_t_vec[it+1, 1] = zrho[1,0]
        zrho_t_vec[it+1, 2] = zrho[0,1]
        zrho_t_vec[it+1, 3] = zrho[1,1]

        drho_dt_1 = np.zeros(4, dtype=complex) # at t
        drho_dt_2 = np.zeros(4, dtype=complex) # at t+dt

        for it2 in range(it+1):
            drho_dt_1[:] += k_full[it2,:,:] @ zrho_t_vec[it-it2,:]
        drho_dt_1 = drho_dt_1*dt

        for it2 in range(it+2):
            drho_dt_2[:] += k_full[it2,:,:] @ zrho_t_vec[it+1-it2,:]
        drho_dt_2 = drho_dt_2*dt


# inverse map
        zrho[0,0] = zrho[0,0] -0.5*dt*(drho_dt_1[0] + drho_dt_2[0])
        zrho[1,0] = zrho[1,0] -0.5*dt*(drho_dt_1[1] + drho_dt_2[1])
        zrho[0,1] = zrho[0,1] -0.5*dt*(drho_dt_1[2] + drho_dt_2[2])
        zrho[1,1] = zrho[1,1] -0.5*dt*(drho_dt_1[3] + drho_dt_2[3])




# correction map
        zrho_t_vec[it+1, 0] = zrho[0,0]
        zrho_t_vec[it+1, 1] = zrho[1,0]
        zrho_t_vec[it+1, 2] = zrho[0,1]
        zrho_t_vec[it+1, 3] = zrho[1,1]        

    return tt, Szt



def calc_Szt(zrho):
    Szt_t = np.real(zrho[0,0] - zrho[1,1])
    return Szt_t


ntraj = 512
tprop = 30.0
dt = 0.05

nt = int(tprop/dt)+1

k1, k3 = calc_kernels(nt, dt, ntraj)

k_full = refine_full_kernel(nt, dt, k1, k3)

tt, Szt = calc_GQME_dynamics(nt, dt, k_full)

# Combine columns
data = np.column_stack((tt, Szt))

# Save
np.savetxt(
    "Sz_t.dat",
    data,
    header="t   Sz(t)",
    fmt="%.8e"
)

#for it in range(4):
#    print("it=",it)
#    print("k1_1212=",k1[it,0,0])
#    print("k3_1212=",k3[it,0,0])


#plt.plot(tt[0:nt-1], k_3_r[0:nt-1], label="GQME")
#plt.plot(tt[0:nt-1], k_3_i[0:nt-1], label="GQME")
plt.plot(tt, Szt, label="GQME")
plt.xlabel('t')
plt.ylabel('Sz(t)')
plt.legend()
#plt.savefig('fig_wf_ho_well_basis.jpeg')
plt.show()
