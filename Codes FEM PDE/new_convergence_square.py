import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def structured_mesh(h):
    # uniform grid mesh gen
    x = np.linspace(0, 1, int(round(1/h))+1)
    y = np.linspace(0, 1, int(round(1/h))+1)
    X, Y = np.meshgrid(x, y)
    points = np.column_stack((X.ravel(), Y.ravel()))
    nx, ny = len(x), len(y)
    triangles = []
    for j in range(ny-1):
        for i in range(nx-1):
            n0 = i + j*nx
            n1 = n0 + 1
            n2 = n0 + nx
            n3 = n2 + 1
            triangles.append([n0, n1, n3])
            triangles.append([n0, n3, n2])
    return points, np.array(triangles, dtype=int)

#  Manufactured Exact Solution
def u_exact(x, y, terms=20):
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def u_exact_grad(x, y, terms=20):
    ux = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    uy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.array([ux, uy])

def assemble_poisson_2d(p, t, f_rhs):
    N = len(p)
    K = lil_matrix((N, N))
    rhs = np.zeros(N)
    quad_pts = np.array([[1/6, 1/6],
                         [2/3, 1/6],
                         [1/6, 2/3]])
    weights = np.array([1/6, 1/6, 1/6])
    
    for tri in t:
        A = p[tri[0]]
        B = p[tri[1]]
        C = p[tri[2]]
        area = 0.5 * abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))
        b0 = (B[1]-C[1]); c0 = (C[0]-B[0])
        b1 = (C[1]-A[1]); c1 = (A[0]-C[0])
        b2 = (A[1]-B[1]); c2 = (B[0]-A[0])
        grad_phi0 = np.array([b0, c0])/(2*area)
        grad_phi1 = np.array([b1, c1])/(2*area)
        grad_phi2 = np.array([b2, c2])/(2*area)
        grads = [grad_phi0, grad_phi1, grad_phi2]

        Ke = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                Ke[i,j] = np.dot(grads[i], grads[j]) * (area)

        J = np.column_stack((B-A, C-A))
        Fe = np.zeros(3)
        for (r,s), w in zip(quad_pts, weights):
            shape = np.array([1 - r - s, r, s])
            x_q = A + J @ np.array([r, s])
            f_val = f_rhs(x_q[0], x_q[1])
            detJ = abs(np.linalg.det(J))
            Fe += shape * f_val * w * detJ

        if np.linalg.norm(Fe) < 1e-10:
            print("Warning: zero local load vector on triangle", tri)

        for i, I in enumerate(tri):
            rhs[I] += Fe[i]
            for j, J_idx in enumerate(tri):
                K[I, J_idx] += Ke[i,j]

    print("Global RHS norm:", np.linalg.norm(rhs))
    return K.tocsr(), rhs


def apply_dirichlet(K, rhs, pinned, value=0.0):
    pinned = np.unique(pinned)
    N = K.shape[0]
    mask = np.ones(N, dtype=bool)
    mask[pinned] = False
    from scipy.sparse.linalg import spsolve
    # Modify the system:
    K_mod = K[mask][:, mask]
    rhs_mod = rhs[mask] - K[mask][:, pinned] @ np.full(len(pinned), value)
    u = np.zeros(N)
    u[pinned] = value
    u[mask] = spsolve(K_mod, rhs_mod)
    return u

# L2 and H1 error norms
def compute_error_norms(p, t, u):
    quad_pts = np.array([[1/6, 1/6],
                         [2/3, 1/6],
                         [1/6, 2/3]])
    weights = np.array([1/6, 1/6, 1/6])
    L2_sq = 0.0
    H1_sq = 0.0
    for tri in t:
        A = p[tri[0]]
        B = p[tri[1]]
        C = p[tri[2]]
        area = 0.5 * abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))

        b0 = (B[1]-C[1]); c0 = (C[0]-B[0])
        b1 = (C[1]-A[1]); c1 = (A[0]-C[0])
        b2 = (A[1]-B[1]); c2 = (B[0]-A[0])
        g0 = np.array([b0, c0])/(2*area)
        g1 = np.array([b1, c1])/(2*area)
        g2 = np.array([b2, c2])/(2*area)
        grad_u_h = u[tri[0]]*g0 + u[tri[1]]*g1 + u[tri[2]]*g2
        
        for (r,s), w in zip(quad_pts, weights):
            N0 = 1 - r - s; N1 = r; N2 = s
            x_q = A + np.column_stack((B-A, C-A)) @ np.array([r, s])
            u_h_q = N0*u[tri[0]] + N1*u[tri[1]] + N2*u[tri[2]]
            u_ex_q = u_exact(x_q[0], x_q[1])
            grad_ex_q = u_exact_grad(x_q[0], x_q[1])
            L2_sq += w * area * (u_h_q - u_ex_q)**2
            H1_sq += w * area * np.sum((grad_u_h - grad_ex_q)**2)
    return np.sqrt(L2_sq), np.sqrt(H1_sq)

def u_exact(x, y):
    return (x*(1-x)*y*(1-y))/4

def u_exact_grad(x, y):
    ux = (1 - 2*x) * y * (1 - y) / 4
    uy = (1 - 2*y) * x * (1 - x) / 4
    return np.array([ux, uy])


#  Convergence Study
if __name__ == "__main__":
    # Use a structured mesh and pin boundary nodes by coordinate.
    h_values = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625]
    L2_errors = []
    H1_errors = []
    
    for h in h_values:
        print(f"\n=== Running simulation with h = {h} ===")
        p, t = structured_mesh(h)
        # Directly define boundary nodes:
        pinned_nodes = np.where(
            (np.isclose(p[:,0], 0.0)) | (np.isclose(p[:,0], 1.0)) |
            (np.isclose(p[:,1], 0.0)) | (np.isclose(p[:,1], 1.0))
        )[0]
        
        def f_rhs(x, y):
            return 0.5*(x*(1-x) + y*(1-y))
        K, rhs = assemble_poisson_2d(p, t, f_rhs)

        K = 0.5*(K+K.T)
        u = apply_dirichlet(K, rhs, pinned_nodes, 0.0)

        u_ex = np.array([u_exact(x, y) for x, y in p])
        plt.figure()
        plt.tricontourf(p[:,0], p[:,1], t, u, levels=20, cmap="magma")
        plt.title("FEM solution u")
        plt.colorbar()

        plt.figure()
        plt.tricontourf(p[:,0], p[:,1], t, u_ex, levels=20, cmap="magma")
        plt.title("Exact solution u_exact")
        plt.colorbar()
        plt.show()
        L2_err, H1_err = compute_error_norms(p, t, u)
        L2_errors.append(L2_err)
        H1_errors.append(H1_err)
        print(f"h = {h:.4e} -> L2 error = {L2_err:.3e}, H1 error = {H1_err:.3e}")
    
    # Plot convergence results:
    plt.figure()
    h_arr = np.array(h_values)
    plt.loglog(h_values, L2_errors, 'o-', label='L2 error')
    plt.loglog(h_values, H1_errors, 's-', label='H1 error')
    # Reference slopes:
    ref_L2 = L2_errors[0] / (h_values[0]**2) * h_arr**2
    ref_H1 = H1_errors[0] / (h_values[0]) * h_arr
    plt.loglog(h_arr, ref_L2, 'k--', label='$O(h^2)$')
    plt.loglog(h_arr, ref_H1, 'k:', label='$O(h)$')
    plt.xlabel("Mesh size h")
    plt.ylabel("Error norm")
    plt.title("Convergence Study: Error norm versus mesh size")
    plt.legend()
    plt.grid(True, which="both", ls=":")
    plt.show()

    # Estimate slopes:
    log_h = np.log(h_arr)
    log_L2 = np.log(L2_errors)
    log_H1 = np.log(H1_errors)
    slope_L2 = np.polyfit(log_h, log_L2, 1)[0]
    slope_H1 = np.polyfit(log_h, log_H1, 1)[0]
    print(f"Estimated L2 convergence rate: {slope_L2:.2f}")
    print(f"Estimated H1 convergence rate: {slope_H1:.2f}")
