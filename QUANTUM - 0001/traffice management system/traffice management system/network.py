import networkx as nx
import matplotlib.pyplot as plt

# Create traffic road network
G = nx.Graph()

# 4 traffic intersections
intersections = ["J1", "J2", "J3", "J4"]

G.add_nodes_from(intersections)

# Roads connecting the intersections
roads = [
    ("J1", "J2"),
    ("J1", "J3"),
    ("J2", "J4"),
    ("J3", "J4"),
    ("J2", "J3"),
]

G.add_edges_from(roads)

if __name__ == "__main__":
    # Display network
    pos = nx.spring_layout(G, seed=42)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=2000,
        node_color="lightblue",
        font_size=12,
        font_weight="bold",
    )

    plt.title("4-Junction Traffic Network")
    plt.show()
