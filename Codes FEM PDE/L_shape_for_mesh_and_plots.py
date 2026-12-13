import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.spatial import Delaunay
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

def generate_polar_L_mesh(Nr=10, Ntheta=20, r_min=1e-3):

    r = np.linspace(r_min, 1.0, Nr)
    theta = np.linspace(0, 3*np.pi/2, Ntheta)
    points = []
    for ri in r:
        for ti in theta:
            x = ri * np.cos(ti)
            y = ri * np.sin(ti)
            points.append((x,y))
    points = np.array(points)

    triangles = []
    for i in range(Nr-1):
        for j in range(Ntheta-1):
            n0 = i*Ntheta + j
            n1 = (i+1)*Ntheta + j
            n2 = (i+1)*Ntheta + (j+1)
            n3 = i*Ntheta + (j+1)
            triangles.append([n0,n1,n2])
            triangles.append([n0,n2,n3])

    triangles = np.array(triangles)

    print(f"Polar graded L-mesh: {len(points)} points, {len(triangles)} triangles")
    return points, triangles


def u_exact(x, y):
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    theta = np.where(theta<0, theta+2*np.pi, theta)
    return r**(2/3) * np.sin(2*theta/3)

def u_exact_grad_cart(x, y):
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)
    theta = np.where(theta<0, theta+2*np.pi, theta)
    dudr = (2/3)*r**(-1/3)*np.sin(2*theta/3)
    dudtheta = (2/3)*r**(2/3)*np.cos(2*theta/3)
    dux = dudr*np.cos(theta) - dudtheta*np.sin(theta)/r
    duy = dudr*np.sin(theta) + dudtheta*np.cos(theta)/r
    return np.column_stack((dux, duy))

def assemble(p, t):
    N = len(p)
    K = lil_matrix((N,N))
    rhs = np.zeros(N)
    quad_pts = np.array([[1/6,1/6],[2/3,1/6],[1/6,2/3]])
    weights = np.array([1/6,1/6,1/6])
    
    for tri in t:
        A, B, C = p[tri]
        area = 0.5*np.abs(np.linalg.det(np.array([[B[0]-A[0], C[0]-A[0]], [B[1]-A[1], C[1]-A[1]]])))
        if area < 1e-14:
            continue
        grads = [
            np.array([B[1]-C[1], C[0]-B[0]])/(2*area),
            np.array([C[1]-A[1], A[0]-C[0]])/(2*area),
            np.array([A[1]-B[1], B[0]-A[0]])/(2*area)
        ]
        for i in range(3):
            for j in range(3):
                K[tri[i],tri[j]] += np.dot(grads[i],grads[j])*area
    return K.tocsr(), rhs

def identify_boundary_nodes(p):
    tol=1e-8
    boundary = []
    for i,(x,y) in enumerate(p):
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y,x)
        theta = theta if theta>=0 else theta+2*np.pi
        if abs(r-1)<tol or abs(theta)<tol or abs(theta-3*np.pi/2)<tol:
            boundary.append(i)
    return np.array(boundary)

def apply_dirichlet(K, rhs, p, boundary_nodes):
    N = len(p)
    u = np.zeros(N)
    mask = np.ones(N,dtype=bool)
    mask[boundary_nodes]=False
    u[boundary_nodes]=np.array([u_exact(p[i,0],p[i,1]) for i in boundary_nodes])
    rhs_mod = rhs[mask] - K[mask][:,boundary_nodes]@u[boundary_nodes]
    u[mask] = spsolve(K[mask][:,mask], rhs_mod)
    return u

def compute_error(p,t,u):
    quad_pts = np.array([[1/3,1/3],[0.6,0.2],[0.2,0.6],[0.2,0.2]])
    weights = np.array([0.25,0.25,0.25,0.25])
    L2=0.0
    H1=0.0
    for tri in t:
        A,B,C=p[tri]
        area=0.5*np.abs(np.linalg.det(np.array([[B[0]-A[0],C[0]-A[0]],[B[1]-A[1],C[1]-A[1]]])))
        grads = [
            np.array([B[1]-C[1],C[0]-B[0]])/(2*area),
            np.array([C[1]-A[1],A[0]-C[0]])/(2*area),
            np.array([A[1]-B[1],B[0]-A[0]])/(2*area)
        ]
        uh_grad = sum(u[tri[i]]*grads[i] for i in range(3))
        for (r,s),w in zip(quad_pts,weights):
            xq = (1-r-s)*A + r*B + s*C
            uh = (1-r-s)*u[tri[0]] + r*u[tri[1]] + s*u[tri[2]]
            uex = u_exact(xq[0],xq[1])
            grad_uex = u_exact_grad_cart(xq[0],xq[1])[0]
            L2 += w*area*(uh-uex)**2
            H1 += w*area*np.sum((uh_grad - grad_uex)**2)
    return np.sqrt(L2), np.sqrt(H1)

def visualize_mesh_and_solution(p, t, u, h):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: Mesh visualization
    ax1.triplot(p[:, 0], p[:, 1], t, 'k-', lw=0.5, alpha=0.7)
    ax1.set_aspect('equal')
    ax1.set_xlim(-1.1, 1.1)
    ax1.set_ylim(-1.1, 1.1)
    ax1.set_title(f'Mesh (h={h:.1f})', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Highlight the domain boundary
    theta = np.linspace(0, 3*np.pi/2, 100)
    bdry_x = np.cos(theta)
    bdry_y = np.sin(theta)
    ax1.plot(bdry_x, bdry_y, 'r-', lw=2)
    ax1.plot([0, 0], [0, -1], 'r-', lw=2)
    ax1.plot([0, 1], [0, 0], 'r-', lw=2)
    
    # Right panel: Solution visualization
    tri = Triangulation(p[:, 0], p[:, 1], t)
    contour = ax2.tripcolor(tri, u, cmap='viridis', shading='gouraud')
    ax2.set_aspect('equal')
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_title(f'Computed Solution (h={h:.1f})', fontsize=14)
    fig.colorbar(contour, ax=ax2, label='u(x,y)')
    
    # Plot the boundary on the solution plot too
    ax2.plot(bdry_x, bdry_y, 'k-', lw=1.5)
    ax2.plot([0, 0], [0, -1], 'k-', lw=1.5)
    ax2.plot([0, 1], [0, 0], 'k-', lw=1.5)
    
    plt.tight_layout()
    return fig

if __name__=='__main__':
    h_list = [0.2,0.1,0.05,0.025,0.0125]
    L2s=[]
    H1s=[]
    
    # Use the middle mesh size for visualization
    vis_mesh_index = 1  # Use h=0.1
    
    for i, h in enumerate(h_list):
        Nr = int(np.ceil(1/h))
        Ntheta = int(np.ceil(3*np.pi/2/h))
        p, t = generate_polar_L_mesh(Nr, Ntheta)
        K, rhs = assemble(p, t)
        boundary_nodes = identify_boundary_nodes(p)
        u = apply_dirichlet(K, rhs, p, boundary_nodes)
        L2, H1 = compute_error(p, t, u)
        print(f"h = {h:.4f}, L2 error = {L2:.4e}, H1 error = {H1:.4e}")
        L2s.append(L2)
        H1s.append(H1)
        
        # Create the mesh and solution visualization for selected mesh size
        if i == vis_mesh_index:
            vis_fig = visualize_mesh_and_solution(p, t, u, h)
            vis_fig.savefig(f'L_shape_mesh_and_solution_h{h:.4f}.png', dpi=300, bbox_inches='tight')

    # Fit lines to log-log data
    log_h = np.log(h_list)
    log_L2 = np.log(L2s)
    log_H1 = np.log(H1s)

    L2_slope, L2_intercept = np.polyfit(log_h, log_L2, 1)
    H1_slope, H1_intercept = np.polyfit(log_h, log_H1, 1)

    # Print convergence rates
    print("\nConvergence Analysis:")
    print(f"L2 error expected slope ~0.67, computed: {L2_slope:.2f}")
    print(f"H1 error expected slope ~0.33, computed: {H1_slope:.2f}")

    # Generate reference curves
    h_ref = np.array([min(h_list), max(h_list)])
    L2_fit = np.exp(L2_intercept) * h_ref**L2_slope
    H1_fit = np.exp(H1_intercept) * h_ref**H1_slope

    # --- Convergence Rate Plotting ---
    plt.figure(figsize=(10, 7))
    plt.loglog(h_list, L2s, 'o-', label=f"L2 error (slope={L2_slope:.2f})")
    plt.loglog(h_list, H1s, 's-', label=f"H1 error (slope={H1_slope:.2f})")

    # Reference slopes
    plt.loglog(h_list, np.array(h_list)**(2/3), 'k-.', label=r"$\mathcal{O}(h^{2/3})$")
    plt.loglog(h_list, np.array(h_list)**(1/3), 'k--', label=r"$\mathcal{O}(h^{1/3})$")

    # Fitted lines
    plt.loglog(h_ref, L2_fit, 'b--', alpha=0.7)
    plt.loglog(h_ref, H1_fit, 'r--', alpha=0.7)

    plt.xlabel("Mesh size $h$", fontsize=14)
    plt.ylabel("Error norms", fontsize=14)
    plt.title("Convergence Rates on L-shaped Domain", fontsize=16)
    plt.grid(True, which='both', linestyle=':')
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig('L_shape_convergence_rates.png', dpi=300, bbox_inches='tight')
    plt.show()