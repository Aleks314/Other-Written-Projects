import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.tri as mtri

def distmesh2d(fd, fh, h0, bbox, pfix=None, *args):
    """
    Python version of the "distmesh2d" function from Persson and Strang's
    "A Simple Mesh Generator in MATLAB" (c) 2004.
    """
    if pfix is None:
        pfix = np.empty((0, 2))

    # Constants
    dptol = 0.001
    ttol = 0.1
    Fscale = 1.2
    deltat = 0.2
    geps = 0.001 * h0
    deps = np.sqrt(np.finfo(float).eps) * h0

    # Create initial distribution in bounding box
    x_vals = np.arange(bbox[0, 0], bbox[1, 0] + 0.5 * h0, h0)
    y_vals = np.arange(bbox[0, 1], bbox[1, 1] + 0.5 * (h0 * np.sqrt(3)/2), h0 * np.sqrt(3)/2)
    X, Y = np.meshgrid(x_vals, y_vals)
    X[1::2, :] += 0.5 * h0
    p = np.column_stack((X.ravel(), Y.ravel()))

    # Remove points outside the region and apply rejection method
    d = fd(p, *args)
    inside_mask = d < geps
    p = p[inside_mask, :]

    r0 = 1.0 / (fh(p, *args) ** 2)
    keep_prob = r0 / np.max(r0)
    rand_vals = np.random.rand(len(p))
    p = p[rand_vals < keep_prob, :]

    p = np.vstack((pfix, p))
    N = len(p)
    pold = np.inf * np.ones_like(p)
    t = np.empty((0, 3), dtype=np.int32)

    it = 0
    max_it = 200  # Add maximum iterations to prevent infinite loops
    
    while it < max_it:
        it += 1
        
        # Retriangulate if points moved significantly
        move_norm = np.sqrt(np.sum((p - pold)**2, axis=1)) / h0
        if np.max(move_norm) > ttol:
            pold = p.copy()
            tri = Delaunay(p)
            t_all = tri.simplices
            pmid = np.mean(p[t_all], axis=1)
            inside_tri_mask = fd(pmid, *args) < -geps
            t = t_all[inside_tri_mask]

        bars = np.vstack((t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]))
        bars = np.sort(bars, axis=1)
        bars = np.unique(bars, axis=0)

        barvec = p[bars[:, 0]] - p[bars[:, 1]]
        L = np.sqrt(np.sum(barvec**2, axis=1))
        
        midpoints = 0.5 * (p[bars[:, 0]] + p[bars[:, 1]])
        hbars = fh(midpoints, *args)
        
        L0 = hbars * Fscale * np.sqrt(np.sum(L**2) / np.sum(hbars**2))
        
        F = np.maximum(L0 - L, 0.0)
        Fvec = (F / L)[:, None] * barvec
        Fvec[np.isnan(Fvec)] = 0.0
        
        Ftot = np.zeros_like(p)
        np.add.at(Ftot, bars[:, 0],  Fvec)
        np.add.at(Ftot, bars[:, 1], -Fvec)
        
        nfix = len(pfix)
        if nfix > 0:
            Ftot[:nfix] = 0.0
        
        p = p + deltat * Ftot
        
        d = fd(p, *args)
        outside_idx = d > 0
        if np.any(outside_idx):
            dgradx = (fd(p[outside_idx] + [deps, 0], *args) - d[outside_idx]) / deps
            dgrady = (fd(p[outside_idx] + [0, deps], *args) - d[outside_idx]) / deps
            p[outside_idx, 0] -= d[outside_idx] * dgradx
            p[outside_idx, 1] -= d[outside_idx] * dgrady
        
        interior = d < -geps
        movement = deltat * Ftot[interior]
        max_move = np.max(np.sqrt(np.sum(movement**2, axis=1)) / h0) if np.any(interior) else 0.0
        if max_move < dptol:
            break
    
    return p, t

def lshape_fd(p):
    """Distance function for L-shaped domain"""
    x, y = p[:, 0], p[:, 1]

    d = np.zeros_like(x)
    
    outside = (x > 0) & (y < 0)
    

    inside = ~outside
    if np.any(inside):
        # Distance to outer boundary (square with sides at +/-1)
        d1 = 1.0 - np.maximum(np.abs(x[inside]), np.abs(y[inside]))
        
        inner_dist = np.minimum(
            np.abs(x[inside] - 0),  # Distance to vertical line at x=0
            np.abs(y[inside] - 0)   # Distance to horizontal line at y=0
        )
        inner_dist[((x[inside] < 0) | (y[inside] > 0))] = float('inf')  # Only consider points near the corner
        
        # The signed distance is negative inside is the min distance to any boundary
        d[inside] = -np.minimum(d1, inner_dist)

    if np.any(outside):
        # Distance to the re-entrant corner boundaries
        d[outside] = np.minimum(
            x[outside],
            -y[outside]     
        )
    
    return d

def size_function(p, h0=0.1):
    """Uniform mesh size function"""
    return h0 * np.ones(len(p))

def u_exact(x, y):
    # Exact analytical sol
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    
    theta = np.where(theta < 0, theta+2*np.pi, theta)
    
    if isinstance(r, np.ndarray):
        mask = r < 1e-10
        if np.any(mask):
            result = np.zeros_like(r, dtype=float)
            valid = ~mask
            result[valid] = r[valid]**(2/3) * np.sin(2*theta[valid]/3)
            return result
    elif r < 1e-10:
        return 0.0
        
    return r**(2/3) * np.sin(2*theta/3)

def u_exact_grad_cart(x, y):
    # Exact gradient in Cartes coord of sol
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    theta = np.where(theta < 0, theta+2*np.pi, theta)
    
    if isinstance(r, np.ndarray):
        small_r = r < 1e-10
        r = np.where(small_r, 1e-10, r)
    else:
        if r < 1e-10:
            r = 1e-10
    
    # Derivatives in polar
    dudr = (2/3) * r**(-1/3) * np.sin(2*theta/3)
    dudtheta = (2/3) * r**(2/3) * np.cos(2*theta/3)
    
    # Convert to cartesian
    dux = dudr * np.cos(theta) - dudtheta * np.sin(theta)/r
    duy = dudr * np.sin(theta) + dudtheta * np.cos(theta)/r
    
    if isinstance(r, np.ndarray):
        dux = np.where(small_r, 0.0, dux)
        duy = np.where(small_r, 0.0, duy)
    
    return np.column_stack((dux, duy))

def assemble(p, t):
    #Assemble stiffness matrix and right-hand side for Poisson equation
    N = len(p)
    K = lil_matrix((N, N))
    rhs = np.zeros(N)
    
    # need to define f
    # For the sing solution u(r,theta) = r^(2/3) * sin(2theta/3), 
    # f = 0 because u is harmonic except at the origin
    
    # Gauss quadrature points for triangles
    quad_pts = np.array([[1/3, 1/3], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]])
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    
    for tri in t:
        A, B, C = p[tri]
        
        area = 0.5*np.abs(np.linalg.det(np.array([[B[0]-A[0], C[0]-A[0]], 
                                                  [B[1]-A[1], C[1]-A[1]]])))
        
        if area < 1e-14:  # Skip degenerate triangles
            continue
            
        # Calculate gradient of basis functions
        grads = [
            np.array([B[1]-C[1], C[0]-B[0]])/(2*area),
            np.array([C[1]-A[1], A[0]-C[0]])/(2*area),
            np.array([A[1]-B[1], B[0]-A[0]])/(2*area)
        ]
        
        # Assemble local stiffness matrix
        for i in range(3):
            for j in range(3):
                K[tri[i], tri[j]] += np.dot(grads[i], grads[j]) * area
    
    # For stability add small amount to the diagonal so well conditioned
    K = K.tocsr()
    K.setdiag(K.diagonal() + 1e-10)
    
    return K, rhs

def identify_boundary_nodes(p):
    tol = 1e-8
    boundary = []
    
    for i, (x, y) in enumerate(p):
        if (abs(abs(x) - 1.0) < tol or 
            abs(abs(y) - 1.0) < tol or
            (x > -tol and x < 1.0+tol and abs(y) < tol and y < 0) or  # Inner horizontal edge
            (y > -tol and y < 1.0+tol and abs(x) < tol and x < 0)):   # Inner vertical edge
            boundary.append(i)
    
    return np.array(boundary)

def apply_dirichlet(K, rhs, p, boundary_nodes):
    # Dirichlet BCs
    N = len(p)
    u = np.zeros(N)
    mask = np.ones(N, dtype=bool)
    mask[boundary_nodes] = False
    
    # Set boundary values using exact solution
    u[boundary_nodes] = np.array([u_exact(p[i, 0], p[i, 1]) for i in boundary_nodes])
    
    # Modify RHS
    rhs_mod = rhs[mask] - K[mask][:, boundary_nodes] @ u[boundary_nodes]
    
    # Solve reduced sys
    u[mask] = spsolve(K[mask][:, mask], rhs_mod)
    
    return u

def compute_error(p, t, u):
    #L2 and H1 error norms
    # Quadrature points and weights
    quad_pts = np.array([[1/3, 1/3], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]])
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    
    L2 = 0.0
    H1 = 0.0
    
    for tri in t:
        A, B, C = p[tri]
        
        area = 0.5*np.abs(np.linalg.det(np.array([[B[0]-A[0], C[0]-A[0]], 
                                                  [B[1]-A[1], C[1]-A[1]]])))
        
        grads = [
            np.array([B[1]-C[1], C[0]-B[0]])/(2*area),
            np.array([C[1]-A[1], A[0]-C[0]])/(2*area),
            np.array([A[1]-B[1], B[0]-A[0]])/(2*area)
        ]
        
        # Calculate gradient of numerical solution (constant per element)
        uh_grad = sum(u[tri[i]]*grads[i] for i in range(3))
        
        for (r, s), w in zip(quad_pts, weights):

            xq = (1-r-s)*A + r*B + s*C
            
            uh = (1-r-s)*u[tri[0]] + r*u[tri[1]] + s*u[tri[2]]
            
            uex = u_exact(xq[0], xq[1])
            grad_uex = u_exact_grad_cart(xq[0], xq[1])[0]
            
            # squared errors
            L2 += w * area * (uh - uex)**2
            H1 += w * area * np.sum((uh_grad - grad_uex)**2)
    
    return np.sqrt(L2), np.sqrt(H1)

def plot_mesh_and_solution(p, t, u, title="L-shaped Domain FEM Solution"):
    """Plot the mesh and solution"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot mesh
    ax1.triplot(p[:, 0], p[:, 1], t, 'b-', lw=0.5)
    ax1.set_aspect('equal')
    ax1.set_title("Mesh")
    ax1.set_xlim([-1.1, 1.1])
    ax1.set_ylim([-1.1, 1.1])
    
    # Plot solution
    triang = mtri.Triangulation(p[:, 0], p[:, 1], t)
    im = ax2.tripcolor(triang, u, cmap='viridis', shading='gouraud')
    ax2.set_aspect('equal')
    ax2.set_title("Solution")
    ax2.set_xlim([-1.1, 1.1])
    ax2.set_ylim([-1.1, 1.1])

    fig.colorbar(im, ax=ax2)
    
    fig.suptitle(title)
    plt.tight_layout()
    
    return fig

if __name__ == '__main__':

    h_list = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.0031325,0.0015625]
    #h_list = [0.02, 0.01, 0.005, 0.0025,0.00125,0.000625]
    L2s = []
    H1s = []

    # L shape domain corners
    pfix = np.array([
        [-1.0, -1.0], [-1.0, 0.0], [-1.0, 1.0],
        [0.0, -1.0], [0.0, 0.0], [0.0, 1.0],
        [1.0, -1.0], [1.0, 0.0], [1.0, 1.0]
    ])
    # Remove the point in the reentrant corner
    pfix = pfix[(pfix[:, 0] < 0.5) | (pfix[:, 1] < 0.5)]
    
    # additional fixed points on the boundary for stability
    theta = np.linspace(0, 3*np.pi/2, 20)
    r = 1.0  # Radius of the outer boundary
    bnd_pts_x = r * np.cos(theta)
    bnd_pts_y = r * np.sin(theta)
    bnd_pts = np.column_stack((bnd_pts_x, bnd_pts_y))
    
    inner_points = 10
    inner_y = np.linspace(0, -1, inner_points)[1:]  # Skip the origin
    inner_x = np.zeros(len(inner_y))
    inner_pts_1 = np.column_stack((inner_x, inner_y))
    
    inner_x = np.linspace(0, 1, inner_points)[1:]  # Skip the origin
    inner_y = np.zeros(len(inner_x))
    inner_pts_2 = np.column_stack((inner_x, inner_y))

    all_fixed_pts = np.vstack((pfix, bnd_pts, inner_pts_1, inner_pts_2))
    
    all_fixed_pts = np.unique(all_fixed_pts, axis=0)
    
    np.random.seed(42)
    
    for h in h_list:
        print(f"\nRunning with mesh size h = {h}")
        
        bbox = np.array([[-1.0, -1.0], [1.0, 1.0]])
        p, t = distmesh2d(lshape_fd, lambda p: size_function(p, h), h, bbox, all_fixed_pts)
        
        print(f"Generated mesh with {len(p)} nodes and {len(t)} triangles")
        
        K, rhs = assemble(p, t)
        
        boundary_nodes = identify_boundary_nodes(p)
        print(f"Found {len(boundary_nodes)} boundary nodes")
        
        u = apply_dirichlet(K, rhs, p, boundary_nodes)
        
        # errors
        L2, H1 = compute_error(p, t, u)
        print(f"L2 error = {L2:.4e}, H1 error = {H1:.4e}")
        
        L2s.append(L2)
        H1s.append(H1)
        
        if abs(h - 0.05) < 1e-8:
            fig = plot_mesh_and_solution(p, t, u)
            plt.savefig(f"lshape_h{h:.4f}.png", dpi=150)
    
    # Check for NaN vals
    valid_indices = ~np.isnan(L2s) & ~np.isnan(H1s)
    valid_h = np.array(h_list)[valid_indices]
    valid_L2 = np.array(L2s)[valid_indices]
    valid_H1 = np.array(H1s)[valid_indices]
    
    if len(valid_h) > 1:
        # Fit lines to log-log data
        log_h = np.log(valid_h)
        log_L2 = np.log(valid_L2)
        log_H1 = np.log(valid_H1)
        
        L2_slope, L2_intercept = np.polyfit(log_h, log_L2, 1)
        H1_slope, H1_intercept = np.polyfit(log_h, log_H1, 1)
        
        print("\nConvergence Analysis:")
        print(f"L2 error expected slope ~0.67, computed: {L2_slope:.2f}")
        print(f"H1 error expected slope ~0.33, computed: {H1_slope:.2f}")

        #reference curves
        h_ref = np.array([min(valid_h), max(valid_h)])
        L2_fit = np.exp(L2_intercept) * h_ref**L2_slope
        H1_fit = np.exp(H1_intercept) * h_ref**H1_slope
        
        plt.figure(figsize=(10, 7))
        
        plt.loglog(valid_h, valid_L2, 'o-', label=f"L2 error (slope={L2_slope:.2f})")
        plt.loglog(valid_h, valid_H1, 's-', label=f"H1 error (slope={H1_slope:.2f})")
        
        plt.loglog(valid_h, np.array(valid_h)**(2/3), 'k-.', label=r"$\mathcal{O}(h^{2/3})$")
        plt.loglog(valid_h, np.array(valid_h)**(1/3), 'k--', label=r"$\mathcal{O}(h^{1/3})$")
        
        plt.loglog(h_ref, L2_fit, 'b--', alpha=0.7)
        plt.loglog(h_ref, H1_fit, 'r--', alpha=0.7)
        
        plt.xlabel("Mesh size $h$", fontsize=14)
        plt.ylabel("Error norms", fontsize=14)
        plt.title("Convergence Rates on L-shaped Domain (Ungraded Mesh)", fontsize=16)
        plt.grid(True, which='both', linestyle=':')
        plt.legend(fontsize=12)
        plt.tight_layout()
        
        plt.savefig("lshape_convergence.png", dpi=150)
        plt.show()
    else:
        print("Not enough valid data points to fit convergence lines.")
        print("Raw errors:", L2s, H1s)