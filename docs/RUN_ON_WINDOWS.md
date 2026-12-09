# Running Sentinel Canada on Windows

Notes from setting up the project on a Windows laptop.

## Prerequisites
- Docker Desktop (needs WSL 2: run `wsl --install` in an admin PowerShell, then restart)
- Anaconda or Miniconda, Node 20+, Git

## Python environment
Python 3.14 is too new for some ML libraries, so use a separate 3.11 environment:
    conda create -n sentinel python=3.11 -y
    conda activate sentinel
    pip install -r requirements.txt

## Database port
The database runs on port **5433** (not 5432) so it never clashes with another
PostgreSQL already installed on the laptop. `docker-compose.yml` and `.env.example`
already use 5433.

    docker compose up -d db
    alembic upgrade head

Docker Desktop must be open ("Engine running") before `docker compose` works.

## Common errors
- `password authentication failed for user "sentinel"`: another PostgreSQL is on 5432. Use 5433.
- `failed to connect to the docker API`: open Docker Desktop and wait for "Engine running".
