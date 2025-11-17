.PHONY: up down logs ps rebuild clean

# Launch containers in detached mode
up:
	docker compose up -d --build

# Stop and remove containers
down:
	docker compose down

# Stream logs from the mcp-server-qdrant service
logs:
	docker compose logs -f mcp-server-qdrant

# Display active container status
ps:
	docker compose ps

# Rebuild the mcp-server-qdrant image without cache
rebuild:
	docker compose build --no-cache mcp-server-qdrant

# Terminate containers and remove volumes
clean:
	docker compose down -v
