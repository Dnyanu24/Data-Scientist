"""Initialize the schema and algorithm catalog without creating accounts or runs."""
from app.database.session import init_db
from app.services.seed_data import seed_all


def main():
    init_db()
    seed_all()


if __name__ == "__main__":
    main()
