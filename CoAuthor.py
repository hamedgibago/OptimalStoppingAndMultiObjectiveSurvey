# -*- coding: utf-8 -*-
"""Complete Co-authorship Network Analysis with PDF/SVG Export"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter, defaultdict
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD YOUR SCOPUS DATA
# ============================================================================

print("="*60)
print("STEP 1: Loading Scopus Data")
print("="*60)

# Update this path to your actual file
file_path = "scopus_export_Jan 29-2026_181.csv"

try:
    df = pd.read_csv(file_path)
    print(f"✅ Loaded {len(df)} documents")
except FileNotFoundError:
    print(f"❌ File not found: {file_path}")
    print("Please update the file_path variable with your CSV file location")
    exit(1)

# ============================================================================
# 2. PARSE AUTHOR IDs AND NAMES
# ============================================================================

print("\n" + "="*60)
print("STEP 2: Parsing Author IDs and Names")
print("="*60)

def parse_authors(author_ids_str, author_names_str):
    """
    Parse Scopus Author IDs and corresponding names.
    
    Args:
        author_ids_str: String like "12345678; 87654321; 55555555"
        author_names_str: String like "Smith J.; Johnson M.; Williams R."
    
    Returns:
        List of tuples [(author_id, author_name), ...]
    """
    if pd.isna(author_ids_str) or pd.isna(author_names_str):
        return []
    
    # Split by semicolon
    ids = [aid.strip() for aid in str(author_ids_str).split(';')]
    names = [name.strip() for name in str(author_names_str).split(';')]
    
    # Handle potential mismatched lengths
    min_len = min(len(ids), len(names))
    authors = [(ids[i], names[i]) for i in range(min_len)]
    
    return authors

# Parse authors for all documents
df['Authors_Parsed'] = df.apply(
    lambda row: parse_authors(row.get('Author(s) ID', ''), row.get('Author full names', '')), 
    axis=1
)

# Remove documents with no authors
df_with_authors = df[df['Authors_Parsed'].apply(len) > 0].copy()
print(f"✅ Documents with author IDs: {len(df_with_authors)}")
print(f"❌ Documents skipped (no authors): {len(df) - len(df_with_authors)}")

# ============================================================================
# 3. BUILD CO-AUTHORSHIP NETWORK USING AUTHOR IDs
# ============================================================================

print("\n" + "="*60)
print("STEP 3: Building Co-authorship Network")
print("="*60)

def build_coauthorship_network(df, min_collaborations=1, weight_by_citations=False):
    """
    Build co-authorship network using Scopus Author IDs.
    
    Args:
        df: DataFrame with 'Authors_Parsed' column
        min_collaborations: Minimum number of co-authorships to include an edge
        weight_by_citations: If True, weight edges by citation count
    
    Returns:
        NetworkX graph, collaboration dictionary
    """
    G = nx.Graph()
    collaborations = defaultdict(float)
    
    for idx, row in df.iterrows():
        authors = row['Authors_Parsed']
        
        # Skip single-author papers
        if len(authors) < 2:
            continue
        
        # Get weight for this paper
        if weight_by_citations:
            weight = row.get('Cited by', 1)
            if pd.isna(weight) or weight == 0:
                weight = 1
        else:
            weight = 1
        
        # Create all author pairs
        for i in range(len(authors)):
            for j in range(i + 1, len(authors)):
                author1_id, author1_name = authors[i]
                author2_id, author2_name = authors[j]
                
                # Use sorted tuple for undirected edge
                pair = tuple(sorted([author1_id, author2_id]))
                
                # Store collaboration info
                collaborations[pair] += weight
                
                # Store names for node labels
                if not G.has_node(author1_id):
                    G.add_node(author1_id, name=author1_name, papers=set())
                if not G.has_node(author2_id):
                    G.add_node(author2_id, name=author2_name, papers=set())
                
                # Add paper to author's publications
                G.nodes[author1_id]['papers'].add(row.get('DOI', idx))
                G.nodes[author2_id]['papers'].add(row.get('DOI', idx))
    
    # Add edges with weights
    for (author1, author2), weight in collaborations.items():
        if weight >= min_collaborations:
            G.add_edge(author1, author2, weight=weight)
    
    # Convert papers sets to counts
    for node in G.nodes:
        G.nodes[node]['paper_count'] = len(G.nodes[node]['papers'])
        del G.nodes[node]['papers']  # Remove set to save memory
    
    return G, collaborations

# Build the network
G, collaborations = build_coauthorship_network(
    df_with_authors, 
    min_collaborations=1, 
    weight_by_citations=True
)

print(f"✅ Network built with {G.number_of_nodes():,} authors and {G.number_of_edges():,} collaborations")

if G.number_of_nodes() == 0:
    print("❌ No network could be built. Please check your data.")
    exit(1)

# ============================================================================
# 4. NETWORK ANALYSIS
# ============================================================================

print("\n" + "="*60)
print("STEP 4: Network Analysis")
print("="*60)

def analyze_coauthorship_network(G):
    """Calculate and display network metrics."""
    
    print(f"\n📊 Basic Statistics:")
    print(f"  • Number of authors: {G.number_of_nodes():,}")
    print(f"  • Number of collaborations: {G.number_of_edges():,}")
    print(f"  • Network density: {nx.density(G):.4f}")
    print(f"  • Average collaborations per author: {2*G.number_of_edges()/G.number_of_nodes():.2f}")
    
    # Connectivity
    if nx.is_connected(G):
        print(f"  • Network diameter: {nx.diameter(G)}")
        print(f"  • Average shortest path length: {nx.average_shortest_path_length(G):.3f}")
    else:
        components = list(nx.connected_components(G))
        print(f"  • Connected components: {len(components)}")
        largest_comp = max(components, key=len)
        print(f"  • Largest component size: {len(largest_comp)} authors ({len(largest_comp)/G.number_of_nodes()*100:.1f}%)")
    
    # Top collaborators by degree
    degrees = dict(G.degree())
    top_degree = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\n🏆 Top 10 Most Connected Authors (by unique co-authors):")
    for i, (author_id, degree) in enumerate(top_degree, 1):
        author_name = G.nodes[author_id].get('name', author_id)[:50]
        print(f"  {i:2d}. {author_name:50s} | Co-authors: {degree:3d} | Papers: {G.nodes[author_id]['paper_count']}")
    
    # Top by weighted degree
    weighted_deg = dict(G.degree(weight='weight'))
    top_weighted = sorted(weighted_deg.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\n💪 Top 10 Authors by Collaboration Strength (weighted by citations):")
    for i, (author_id, strength) in enumerate(top_weighted, 1):
        author_name = G.nodes[author_id].get('name', author_id)[:50]
        print(f"  {i:2d}. {author_name:50s} | Strength: {strength:.1f}")
    
    return degrees, weighted_deg

degrees, weighted_deg = analyze_coauthorship_network(G)

# ============================================================================
# 5. IMPROVED VISUALIZATION WITH PDF AND SVG EXPORT
# ============================================================================

print("\n" + "="*60)
print("STEP 5: Generating Visualization (PNG, PDF, SVG)")
print("="*60)

def visualize_coauthorship_network_improved(G, max_nodes=80, title="Co-authorship Network", 
                                            base_filename="coauthorship_network"):
    """
    Visualize co-authorship network and save in multiple formats.
    
    Args:
        G: NetworkX graph
        max_nodes: Maximum nodes to display
        title: Plot title
        base_filename: Base filename for saving (without extension)
    """
    
    # Get largest connected component
    components = list(nx.connected_components(G))
    largest_comp = max(components, key=len)
    G_large = G.subgraph(largest_comp)
    
    # Select top nodes by weighted degree (most important collaborations)
    weighted_deg_sub = dict(G_large.degree(weight='weight'))
    top_nodes = sorted(weighted_deg_sub.items(), key=lambda x: x[1], reverse=True)[:max_nodes]
    top_nodes_list = [node for node, _ in top_nodes]
    G_sub = G_large.subgraph(top_nodes_list)
    
    print(f"🎨 Visualizing {G_sub.number_of_nodes()} top authors with {G_sub.number_of_edges()} collaborations")
    
    # Create figure with larger size (high resolution for printing)
    fig, ax = plt.subplots(figsize=(24, 20), dpi=150)
    
    # ===== IMPROVED LAYOUT WITH MORE SPACING =====
    n_nodes = G_sub.number_of_nodes()
    
    if n_nodes < 50:
        # For smaller networks, use Kamada-Kawai (better spacing)
        pos = nx.kamada_kawai_layout(G_sub, weight='weight')
        # Increase spacing
        pos = {node: pos[node] * 2.5 for node in pos}
    else:
        # For larger networks, use spring with high k (repulsion)
        pos = nx.spring_layout(G_sub, k=5.5, iterations=150, weight='weight', seed=42)
    
    # ===== NODE PROPERTIES =====
    # Node sizes based on paper count
    paper_counts = [max(1, G_sub.nodes[node]['paper_count']) for node in G_sub.nodes]
    min_size, max_size = 300, 2000
    node_sizes = [min_size + (np.log(pc) / np.log(max(paper_counts))) * (max_size - min_size) 
                  for pc in paper_counts]
    
    # Node colors based on weighted degree
    weighted_deg_sub = {node: G_sub.degree(node, weight='weight') for node in G_sub.nodes}
    node_colors = [weighted_deg_sub[node] for node in G_sub.nodes]
    
    # ===== EDGE PROPERTIES =====
    # Only show edges with strength above threshold to reduce clutter
    edge_weights = [(u, v, d['weight']) for u, v, d in G_sub.edges(data=True)]
    if edge_weights:
        strength_threshold = np.percentile([w for _, _, w in edge_weights], 30)
    else:
        strength_threshold = 0
    
    # Draw edges with varying transparency and width
    for u, v, weight in edge_weights:
        if weight >= strength_threshold:
            max_w = max([w for _, _, w in edge_weights])
            width = 1.5 + (weight / max_w) * 4
            alpha = 0.3 + (weight / max_w) * 0.5
            nx.draw_networkx_edges(G_sub, pos, [(u, v)], width=width, alpha=alpha, 
                                  edge_color='gray', ax=ax)
    
    # Draw nodes
    nodes_drawn = nx.draw_networkx_nodes(G_sub, pos, node_size=node_sizes,
                                         node_color=node_colors, cmap='plasma',
                                         alpha=0.85, edgecolors='darkblue', 
                                         linewidths=2, ax=ax)
    
    # ===== LABELING TOP CO-AUTHORS =====
    # Identify top 20 most connected authors
    top_collaborators = sorted(weighted_deg_sub.items(), key=lambda x: x[1], reverse=True)[:20]
    top_collaborator_nodes = [node for node, _ in top_collaborators]
    
    # Create labels with names and collaboration strength
    labels = {}
    label_positions = {}
    
    for node in top_collaborator_nodes[:25]:
        author_name = G_sub.nodes[node].get('name', 'Unknown')
        # Clean and shorten name
        if ',' in author_name:
            parts = author_name.split(',')
            last_name = parts[0].strip()
            first_initial = parts[1].strip()[0] if len(parts) > 1 and parts[1].strip() else ''
            short_name = f"{last_name}, {first_initial}."
        else:
            short_name = author_name[:20]
        
        # Add collaboration strength
        collab_strength = weighted_deg_sub[node]
        labels[node] = f"{short_name}\n({int(collab_strength)})"
        
        # Offset label positions slightly to avoid overlap
        angle = np.random.rand() * 2 * np.pi
        offset_distance = 0.08
        label_positions[node] = (pos[node][0] + np.cos(angle) * offset_distance,
                                 pos[node][1] + np.sin(angle) * offset_distance)
    
    # Draw labels with background for readability
    for node, label in labels.items():
        label_pos = label_positions.get(node, pos[node])
        ax.text(label_pos[0], label_pos[1], label, 
               fontsize=10, #fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", 
                        edgecolor="gray", alpha=0.85),
               ha='center', va='center')
    
    # ===== ADD COLORBAR =====
    sm = plt.cm.ScalarMappable(cmap='plasma', 
                               norm=plt.Normalize(vmin=min(node_colors), 
                                                vmax=max(node_colors)))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label('Collaboration Strength (weighted degree)', fontsize=12, fontweight='bold')
    
    # Title
    #plt.title(title, fontsize=20, fontweight='bold', pad=30)
    
    # Add subtitle with network stats
    stats_text = f"Nodes: {G_sub.number_of_nodes()} | Edges: {G_sub.number_of_edges()} | Density: {nx.density(G_sub):.3f}"
    plt.suptitle(stats_text, fontsize=18, y=0.98)
    
    plt.axis('off')
    plt.tight_layout()
    
    # ===== SAVE IN MULTIPLE FORMATS =====
    
    # 1. Save as PNG (high resolution for web/screenshots)
    png_path = f"{base_filename}.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ PNG saved: {png_path}")
    
    # 2. Save as PDF (vector format for publications/presentations)
    pdf_path = f"{base_filename}.pdf"
    plt.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ PDF saved: {pdf_path}")
    
    # 3. Save as SVG (vector format for editing in Illustrator/Inkscape)
    svg_path = f"{base_filename}.svg"
    plt.savefig(svg_path, format='svg', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ SVG saved: {svg_path}")
    
    # Also save a version with transparent background (for presentations)
    png_transparent_path = f"{base_filename}_transparent.png"
    plt.savefig(png_transparent_path, dpi=300, bbox_inches='tight', facecolor='none', transparent=True)
    print(f"✅ PNG (transparent) saved: {png_transparent_path}")
    
    # Display the plot
    plt.show()
    
    # ===== PRINT TOP COLLABORATORS LIST =====
    print("\n" + "="*60)
    print("🏆 TOP 20 MOST CONNECTED AUTHORS (Visible in Network)")
    print("="*60)
    
    for i, (node, strength) in enumerate(top_collaborators[:20], 1):
        author_name = G_sub.nodes[node].get('name', 'Unknown')
        paper_count = G_sub.nodes[node]['paper_count']
        coauthor_count = G_sub.degree(node)
        
        # Clean name
        if ',' in author_name:
            clean_name = author_name.strip()
        else:
            clean_name = author_name
        
        print(f"{i:2d}. {clean_name:50s} | Strength: {strength:8.1f} | Papers: {paper_count:3d} | Co-authors: {coauthor_count:3d}")
    
    return png_path, pdf_path, svg_path

# Generate the visualization in all formats
png_file, pdf_file, svg_file = visualize_coauthorship_network_improved(
    G, 
    max_nodes=80,    
    #title="Co-authorship Network - Top Collaborators Highlighted",
    base_filename="coauthorship_network"
)

# ============================================================================
# 6. EXPORT RESULTS FOR FURTHER ANALYSIS
# ============================================================================

print("\n" + "="*60)
print("STEP 6: Exporting Results")
print("="*60)

# Author-level statistics
author_stats = []
for node in G.nodes:
    author_stats.append({
        'Author_ID': node,
        'Author_Name': G.nodes[node].get('name', 'Unknown'),
        'Paper_Count': G.nodes[node]['paper_count'],
        'Coauthors_Count': G.degree(node),
        'Collaboration_Strength': G.degree(node, weight='weight')
    })

author_df = pd.DataFrame(author_stats)
author_df = author_df.sort_values('Coauthors_Count', ascending=False)
author_df.to_csv('coauthorship_author_stats.csv', index=False)
print("✅ Author statistics saved to 'coauthorship_author_stats.csv'")

# Edge list (collaborations)
edges_df = pd.DataFrame([
    {
        'Author1_ID': u,
        'Author1_Name': G.nodes[u].get('name', u),
        'Author2_ID': v,
        'Author2_Name': G.nodes[v].get('name', v),
        'Collaboration_Strength': d['weight'],
        'Joint_Papers_Estimate': d['weight']
    }
    for u, v, d in G.edges(data=True)
])
edges_df = edges_df.sort_values('Collaboration_Strength', ascending=False)
edges_df.to_csv('coauthorship_edges.csv', index=False)
print("✅ Collaboration edges saved to 'coauthorship_edges.csv'")

# Network summary
summary = {
    'Total_Authors': G.number_of_nodes(),
    'Total_Collaborations': G.number_of_edges(),
    'Network_Density': nx.density(G),
    'Avg_Collaborations_per_Author': 2*G.number_of_edges()/G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
    'Connected_Components': nx.number_connected_components(G),
    'Largest_Component_Size': max(len(c) for c in nx.connected_components(G)) if G.number_of_nodes() > 0 else 0,
}

summary_df = pd.DataFrame([summary])
summary_df.to_csv('coauthorship_network_summary.csv', index=False)
print("✅ Network summary saved to 'coauthorship_network_summary.csv'")

# ============================================================================
# 7. OPTIONAL: COMMUNITY DETECTION
# ============================================================================

print("\n" + "="*60)
print("STEP 7: Community Detection (Research Groups)")
print("="*60)

if G.number_of_nodes() >= 10:
    from networkx.algorithms.community import greedy_modularity_communities
    
    # Detect communities
    communities = list(greedy_modularity_communities(G, weight='weight'))
    
    print(f"✅ Found {len(communities)} research communities")
    
    # Display top 5 communities
    communities_sorted = sorted(communities, key=len, reverse=True)
    
    print(f"\n📚 Top 5 Largest Research Communities:")
    for i, comm in enumerate(communities_sorted[:5], 1):
        print(f"\n  Community {i}: {len(comm)} authors")
        
        # Get top authors in this community
        top_authors = sorted([(node, G.nodes[node]['paper_count']) for node in comm], 
                            key=lambda x: x[1], reverse=True)[:5]
        
        print(f"    Key authors:")
        for author_id, paper_count in top_authors:
            author_name = G.nodes[author_id].get('name', author_id)[:45]
            print(f"      - {author_name:45s} ({paper_count} papers)")
    
    # Export community assignments
    community_assignments = []
    for i, comm in enumerate(communities):
        for node in comm:
            community_assignments.append({
                'Author_ID': node,
                'Author_Name': G.nodes[node].get('name', node),
                'Community_ID': i,
                'Community_Size': len(comm)
            })
    
    community_df = pd.DataFrame(community_assignments)
    community_df.to_csv('coauthorship_communities.csv', index=False)
    print("\n✅ Community assignments saved to 'coauthorship_communities.csv'")
else:
    print("⚠️  Not enough nodes for community detection (<10)")

# ============================================================================
# 8. CREATE A SUMMARY REPORT
# ============================================================================

print("\n" + "="*60)
print("STEP 8: Creating Summary Report")
print("="*60)

# Generate a text summary file
report_path = "coauthorship_analysis_report.txt"

with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("CO-AUTHORSHIP NETWORK ANALYSIS REPORT\n")
    f.write("="*60 + "\n\n")
    
    f.write("NETWORK STATISTICS\n")
    f.write("-"*40 + "\n")
    f.write(f"Total Authors: {G.number_of_nodes():,}\n")
    f.write(f"Total Collaborations: {G.number_of_edges():,}\n")
    f.write(f"Network Density: {nx.density(G):.4f}\n")
    f.write(f"Average Collaborations per Author: {2*G.number_of_edges()/G.number_of_nodes():.2f}\n\n")
    
    f.write("TOP 20 AUTHORS BY COLLABORATION STRENGTH\n")
    f.write("-"*40 + "\n")
    
    weighted_deg = dict(G.degree(weight='weight'))
    top_authors = sorted(weighted_deg.items(), key=lambda x: x[1], reverse=True)[:20]
    
    for i, (author_id, strength) in enumerate(top_authors, 1):
        author_name = G.nodes[author_id].get('name', 'Unknown')
        paper_count = G.nodes[author_id]['paper_count']
        coauthor_count = G.degree(author_id)
        f.write(f"{i:2d}. {author_name[:60]:60s} | Strength: {strength:8.1f} | Papers: {paper_count:3d} | Co-authors: {coauthor_count:3d}\n")
    
    f.write("\n\nGENERATED FILES\n")
    f.write("-"*40 + "\n")
    f.write(f"1. {png_file} - PNG image (for web/screenshots)\n")
    f.write(f"2. {pdf_file} - PDF vector (for publications)\n")
    f.write(f"3. {svg_file} - SVG vector (for editing)\n")
    f.write("4. coauthorship_network_transparent.png - Transparent background\n")
    f.write("5. coauthorship_author_stats.csv - Author-level metrics\n")
    f.write("6. coauthorship_edges.csv - Collaboration list\n")
    f.write("7. coauthorship_network_summary.csv - Overall statistics\n")
    f.write("8. coauthorship_communities.csv - Research group assignments\n")

print(f"✅ Summary report saved to '{report_path}'")

print("\n" + "="*60)
print("✅ CO-AUTHORSHIP ANALYSIS COMPLETE!")
print("="*60)
print("\n📁 Generated Files:")
print("   📊 IMAGES (ready for publications):")
print(f"      - {png_file} (PNG - web/screenshots)")
print(f"      - {pdf_file} (PDF - publications/presentations)")
print(f"      - {svg_file} (SVG - editable in Illustrator/Inkscape)")
print("      - coauthorship_network_transparent.png (transparent background)")
print("\n   📈 DATA FILES:")
print("      - coauthorship_author_stats.csv (author metrics)")
print("      - coauthorship_edges.csv (collaboration pairs)")
print("      - coauthorship_network_summary.csv (overall stats)")
print("      - coauthorship_communities.csv (research groups)")
print("\n   📄 REPORT:")
print("      - coauthorship_analysis_report.txt")