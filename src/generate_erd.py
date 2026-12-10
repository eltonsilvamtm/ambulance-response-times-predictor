
"""
Student A - Entity Relationship Diagram

Automatically generate an ER diagram
from the actual SQLite database schema.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from sqlalchemy import create_engine, inspect, text


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import config


engine = create_engine(config.DB_URL)


TABLES = [
    "source_manifest",
    "raw_ambulance_incidents",
    "raw_fire_incidents",
    "raw_trolleys",
    "raw_weather"
]


POSITIONS = {
    "source_manifest": (5.5, 11),
    "raw_ambulance_incidents": (0.5, 5.5),
    "raw_fire_incidents": (5.5, 5.5),
    "raw_trolleys": (10.5, 5.5),
    "raw_weather": (15.5, 5.5)
}


WIDTH = 4.5


def main():

    inspector = inspect(engine)

    fig, ax = plt.subplots(
        figsize=(22, 17)
    )

    fig.patch.set_facecolor("white")

    ax.set_xlim(0, 21)
    ax.set_ylim(0, 17)
    ax.axis("off")

    boxes = {}

    with engine.connect() as connection:

        for table in TABLES:

            columns = inspector.get_columns(table)

            primary_keys = inspector.get_pk_constraint(
                table
            )["constrained_columns"]

            foreign_keys = {
                column
                for fk in inspector.get_foreign_keys(table)
                for column in fk["constrained_columns"]
            }

            row_count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            x, y = POSITIONS[table]

            height = 0.95 + len(columns) * 0.27

            color = (
                "#176B58"
                if table == "source_manifest"
                else "#245B88"
            )

            box = FancyBboxPatch(
                (x, y - height),
                WIDTH,
                height,
                boxstyle="round,pad=0.03",
                facecolor="#F7FAFC",
                edgecolor=color,
                linewidth=1.5
            )

            ax.add_patch(box)

            header = FancyBboxPatch(
                (x, y - 0.45),
                WIDTH,
                0.45,
                boxstyle="round,pad=0.02",
                facecolor=color,
                edgecolor=color
            )

            ax.add_patch(header)

            ax.text(
                x + WIDTH / 2,
                y - 0.22,
                table,
                ha="center",
                va="center",
                fontsize=11,
                color="white",
                fontweight="bold"
            )

            for i, column in enumerate(columns):

                name = column["name"]

                markers = []

                if name in primary_keys:
                    markers.append("PK")

                if name in foreign_keys:
                    markers.append("FK")

                prefix = (
                    "/".join(markers)
                    if markers else ""
                )

                ax.text(
                    x + 0.12,
                    y - 0.72 - i * 0.27,
                    prefix,
                    fontsize=8,
                    color=color,
                    fontweight="bold"
                )

                ax.text(
                    x + 0.8,
                    y - 0.72 - i * 0.27,
                    name,
                    fontsize=9,
                    color="#172B3A"
                )

                ax.text(
                    x + WIDTH - 0.12,
                    y - 0.72 - i * 0.27,
                    str(column["type"]),
                    fontsize=7,
                    ha="right",
                    color="#536575"
                )

            ax.text(
                x + WIDTH / 2,
                y - height + 0.13,
                f"{row_count:,} records",
                fontsize=9,
                ha="center",
                color=color,
                fontweight="bold"
            )

            boxes[table] = {
                "x": x,
                "y": y,
                "height": height
            }

    parent = boxes["source_manifest"]

    parent_x = parent["x"] + WIDTH / 2
    parent_y = parent["y"] - parent["height"]

    for table in TABLES:

        if table == "source_manifest":
            continue

        child = boxes[table]

        child_x = child["x"] + WIDTH / 2
        child_y = child["y"]

        middle_y = (parent_y + child_y) / 2

        ax.plot(
            [parent_x, parent_x, child_x, child_x],
            [parent_y, middle_y, middle_y, child_y],
            color="#657786",
            linewidth=1.3
        )

        ax.text(
            child_x + 0.1,
            child_y + 0.1,
            "N",
            fontsize=10,
            fontweight="bold"
        )

    ax.text(
        parent_x + 0.1,
        parent_y - 0.2,
        "1",
        fontsize=10,
        fontweight="bold"
    )

    ax.text(
        10.5,
        14.7,
        "Ambulance Response Times in Dublin",
        fontsize=23,
        ha="center",
        fontweight="bold",
        color="#172B3A"
    )

    ax.text(
        10.5,
        14.1,
        "Raw Data Layer - Entity Relationship Diagram",
        fontsize=16,
        ha="center",
        color="#536575"
    )

    ax.text(
        10.5,
        13.6,
        "2016-2025 | SQLite | SQLAlchemy | Student A",
        fontsize=12,
        ha="center",
        color="#536575"
    )

    ax.text(
        10.5,
        0.25,
        "PK = Primary Key | FK = Foreign Key | "
        "1:N = One-to-Many Relationship",
        fontsize=11,
        ha="center"
    )

    config.FIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for extension in ["png", "pdf", "svg"]:

        output = (
            config.FIG_DIR
            / f"raw_database_erd.{extension}"
        )

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", output)

    plt.close(fig)

    print("\nER DIAGRAM GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
