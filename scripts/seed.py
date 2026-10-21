"""Seed the configured development database with fictional listings."""

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.engine import engine
from app.db.seed import seed_database


def main() -> None:
    with Session(engine) as session:
        database_name = session.scalar(text("SELECT current_database()"))
        print(f"Seeding database: {database_name}")

        result = seed_database(session)
        session.commit()

    print(
        "Inserted "
        f"{result.areas_created} areas, "
        f"{result.aliases_created} aliases, "
        f"{result.properties_created} properties."
    )
    print("Rerunning is safe; existing synthetic rows are reused.")


if __name__ == "__main__":
    main()
