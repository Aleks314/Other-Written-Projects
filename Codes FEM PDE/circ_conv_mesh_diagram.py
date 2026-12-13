import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.tri as mtri

def structured_mesh_circle_cartesian(h):
    x = np.arange(-1, 1+h/2, h)
    y = np.arange(-1, 1+h/2, h)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack((X.ravel(), Y.ravel()))
    r = np.sqrt(pts[:,0]**2 + pts[:,1]**2)
    
    boundary_pts = np.abs(r - 1.0) < h/2
    if np.any(boundary_pts):
        pts[boundary_pts, 0] = pts[boundary_pts, 0] / r[boundary_pts]
        pts[boundary_pts, 1] = pts[boundary_pts, 1] / r[boundary_pts]
    
    p = pts[r <= 1.0 + 1e-12]
    
    r_p = np.sqrt(p[:,0]**2 + p[:,1]**2)
    near_boundary = np.abs(r_p - 1.0) < h/2
    p[near_boundary, 0] = p[near_boundary, 0] / r_p[near_boundary]
    p[near_boundary, 1] = p[near_boundary, 1] / r_p[near_boundary]

    # mesh
    tri = Delaunay(p)
    t = tri.simplices

    A = p[t[:,0]]
    B = p[t[:,1]]
    C = p[t[:,2]]
    centroids = (A + B + C)/3
    r_centroid = np.sqrt(np.sum(centroids**2, axis=1))
    area = 0.5*np.abs((B[:,0]-A[:,0])*(C[:,1]-A[:,1]) - (B[:,1]-A[:,1])*(C[:,0]-A[:,0]))

    keep = (r_centroid <= 1.0 + 1e-10) & (area > 1e-12)
    t = t[keep]
    print(f"Total triangles: {len(tri.simplices)}, Kept after filter: {len(t)}")
    return p, t

def u_exact(x, y):
    r = np.sqrt(x**2 + y**2)
    return r**2*(1 - r**2)

def u_exact_grad_cart(x, y):
    r = np.sqrt(x**2 + y**2)
    if r < 1e-14:
        return np.array([0.0, 0.0])
    
    # du/dr 
    dudr = 2*r - 4*r**3
    
    dux = dudr * (x/r)
    duy = dudr * (y/r)
    
    return np.array([dux, duy])

def f_rhs(x, y):
    return -4 + 16*(x**2 + y**2)

def assemble_poisson_2d(p, t, f):
    N = len(p)
    K = lil_matrix((N,N))
    rhs = np.zeros(N)
    
    quad_pts = np.array([
        [1/6, 1/6],
        [2/3, 1/6],
        [1/6, 2/3]
    ])
    weights = np.array([1/6, 1/6, 1/6])
    
    for tri in t:
        A, B, C = p[tri]
        
        area = 0.5*np.abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))
        if area < 1e-14:
            continue
            
        grads = [
            np.array([(B[1]-C[1]), (C[0]-B[0])])/(2*area),
            np.array([(C[1]-A[1]), (A[0]-C[0])])/(2*area),
            np.array([(A[1]-B[1]), (B[0]-A[0])])/(2*area)
        ]
        
        Ke = np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                Ke[i,j] = np.dot(grads[i], grads[j])*area

        Fe = np.zeros(3)
        
        # x(r,s) = A + (B-A)*r + (C-A)*s
        for q, (r, s) in enumerate(quad_pts):

            x_q = A + r*(B-A) + s*(C-A)
            
            N1 = 1-r-s
            N2 = r
            N3 = s
            shape_vals = np.array([N1, N2, N3])
            
            f_val = f(x_q[0], x_q[1])
            
            Fe += shape_vals * f_val * weights[q] * 2*area  # 2*area is the Jacobian determinant
        
        for i, I in enumerate(tri):
            rhs[I] += Fe[i]
            for j, J in enumerate(tri):
                K[I,J] += Ke[i,j]
    
    return K.tocsr(), rhs

def apply_dirichlet(K, rhs, p, boundary_nodes):
    #' dirichlet bcs
    N = len(rhs)
    mask = np.ones(N, dtype=bool)
    mask[boundary_nodes] = False
    
    boundary_values = np.array([u_exact(p[i,0], p[i,1]) for i in boundary_nodes])
    
    rhs_mod = rhs[mask] - K[mask][:,boundary_nodes] @ boundary_values

    K_mod = K[mask][:,mask]
    u = np.zeros(N)
    u[boundary_nodes] = boundary_values
    u[mask] = spsolve(K_mod, rhs_mod)
    
    return u

def compute_error_norms(p, t, u):
    # L2 and H1 errors
    quad_pts = np.array([
        [1/6, 1/6],
        [2/3, 1/6],
        [1/6, 2/3]
    ])
    weights = np.array([1/6, 1/6, 1/6])
    
    L2_error_squared = 0.0
    H1_error_squared = 0.0
    
    for tri in t:
        A, B, C = p[tri]
        
        area = 0.5*np.abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))
        if area < 1e-14:
            continue
            
        grads = [
            np.array([(B[1]-C[1]), (C[0]-B[0])])/(2*area),
            np.array([(C[1]-A[1]), (A[0]-C[0])])/(2*area),
            np.array([(A[1]-B[1]), (B[0]-A[0])])/(2*area)
        ]
        
        grad_uh = np.zeros(2)
        for i in range(3):
            grad_uh += u[tri[i]] * grads[i]
        
        for q, (r, s) in enumerate(quad_pts):
            x_q = A + r*(B-A) + s*(C-A)
            
            N1 = 1-r-s
            N2 = r
            N3 = s
            
            u_h = N1*u[tri[0]] + N2*u[tri[1]] + N3*u[tri[2]]
            
            u_exact_val = u_exact(x_q[0], x_q[1])
            grad_exact = u_exact_grad_cart(x_q[0], x_q[1])
            
            #squared errors
            L2_error_squared += weights[q] * 2*area * (u_h - u_exact_val)**2
            H1_error_squared += weights[q] * 2*area * np.sum((grad_uh - grad_exact)**2)
    
    return np.sqrt(L2_error_squared), np.sqrt(H1_error_squared)

def visualize_mesh_and_solution(p, t, u, title_mesh="Final Submesh", title_solution="Solution: -Δu=f, u=0 on boundary"):
    """Plot mesh and solution side by side, optimized for paper figures"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left: Mesh plot ---
    ax0 = axes[0]
    ax0.triplot(p[:, 0], p[:, 1], t, color='tab:blue', lw=0.8)
    ax0.set_aspect('equal')
    ax0.set_xlim([-1.05, 1.05])
    ax0.set_ylim([-1.05, 1.05])
    ax0.set_title(title_mesh, fontsize=14)

    # --- Right: Solution plot ---
    ax1 = axes[1]
    triang = mtri.Triangulation(p[:, 0], p[:, 1], t)
    tpc = ax1.tripcolor(triang, u, shading='gouraud', cmap='viridis')
    fig.colorbar(tpc, ax=ax1, orientation='vertical', shrink=0.9, pad=0.05)
    ax1.triplot(p[:, 0], p[:, 1], t, color='k', lw=0.3, alpha=0.4)  # light overlay mesh
    ax1.set_aspect('equal')
    ax1.set_xlim([-1.05, 1.05])
    ax1.set_ylim([-1.05, 1.05])
    ax1.set_title(title_solution, fontsize=14)

    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    h_values = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625]
    L2_errs = []
    H1_errs = []
    nodes_count = []
    boundary_nodes_count = []

    for h in h_values:
        print(f"\n--- h = {h:.4f} ---")
        
        # Generate mesh
        p, t = structured_mesh_circle_cartesian(h)
        
        # Identify boundary nodes more precisely
        r = np.sqrt(p[:,0]**2 + p[:,1]**2)
        boundary_nodes = np.where(np.isclose(r, 1.0, atol=h/10))[0]
        
        # Force boundary points to be exactly on the circle
        p[boundary_nodes,0] = p[boundary_nodes,0] / r[boundary_nodes]
        p[boundary_nodes,1] = p[boundary_nodes,1] / r[boundary_nodes]
        
        # Assemble system
        K, rhs = assemble_poisson_2d(p, t, f_rhs)
        
        # Ensure symmetry (important for solver efficiency and accuracy)
        K = 0.5*(K + K.T)
        
        # Apply boundary conditions with exact solution values
        u = apply_dirichlet(K, rhs, p, boundary_nodes)
        
        # Compute error norms
        L2, H1 = compute_error_norms(p, t, u)
        L2_errs.append(L2)
        H1_errs.append(H1)
        nodes_count.append(len(p))
        boundary_nodes_count.append(len(boundary_nodes))
        
        # Print statistics
        print(f"Nodes: {len(p)}, Boundary nodes: {len(boundary_nodes)}")
        print(f"L2 error = {L2:.4e}, H1 error = {H1:.4e}")
        
        # Visualize solution for the finest mesh
        if abs(h - 0.1) < 1e-8:
            ax = visualize_mesh_and_solution(p, t, u)

    # Calculate and display convergence rates
    log_h = np.log(h_values)
    log_L2 = np.log(L2_errs)
    log_H1 = np.log(H1_errs)
    
    L2_slope, L2_intercept = np.polyfit(log_h, log_L2, 1)
    H1_slope, H1_intercept = np.polyfit(log_h, log_H1, 1)
    
    print(f"\nConvergence Analysis:")
    print(f"Expected L2 rate: 2.0, Achieved: {L2_slope:.2f}")
    print(f"Expected H1 rate: 1.0, Achieved: {H1_slope:.2f}")
    
    # Plot convergence results
    plt.figure(figsize=(10, 8))
    plt.loglog(h_values, L2_errs, 'o-', label=f"L2 error (slope={L2_slope:.2f})")
    plt.loglog(h_values, H1_errs, 's-', label=f"H1 error (slope={H1_slope:.2f})")
    plt.loglog(h_values, np.array(h_values), 'k:', label="O(h)")
    plt.loglog(h_values, np.array(h_values)**2, 'k--', label="O(h²)")
    
    # Add best-fit lines based on calculated slopes
    h_ref = np.array([min(h_values), max(h_values)])
    L2_fit = np.exp(L2_intercept) * h_ref**L2_slope
    H1_fit = np.exp(H1_intercept) * h_ref**H1_slope
    plt.loglog(h_ref, L2_fit, 'b--', alpha=0.5)
    plt.loglog(h_ref, H1_fit, 'r--', alpha=0.5)
    
    plt.legend()
    plt.grid(True, which="both", ls=':')
    plt.xlabel("Mesh size h")
    plt.ylabel("Error norm")
    plt.title("Convergence on Unit Disk (Cartesian mesh)")
    
    # Display node count information
    plt.figure(figsize=(8, 6))
    plt.plot(h_values, nodes_count, 'o-', label="Total nodes")
    plt.plot(h_values, boundary_nodes_count, 's-', label="Boundary nodes")
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("Mesh size h")
    plt.ylabel("Node count")
    plt.title("Mesh size vs. Node count")
    plt.legend()
    plt.grid(True)
    
    plt.show()
    
    # Print tabulated results
    print("\nMesh size h | Nodes | Boundary | L2 error | H1 error")
    print("-" * 60)
    for i, h in enumerate(h_values):
        print(f"{h:10.5f} | {nodes_count[i]:5d} | {boundary_nodes_count[i]:8d} | {L2_errs[i]:.2e} | {H1_errs[i]:.2e}")