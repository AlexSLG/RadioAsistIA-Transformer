# RadioAsist IA — atajos de operación.
# En Windows sin "make", use el equivalente:  .\scripts\radioasist.ps1 <objetivo>
#
#   make up          levanta todo en CPU (PC del equipo)
#   make up-gpu      levanta todo con GPU NVIDIA (PC de laboratorio, RTX 5070, CUDA 12.8)
#   make index       descarga el subconjunto de Hugging Face, llena el RAG y calibra umbrales
#   make seed        crea usuarios, pacientes y citas ficticios
#   make eval        métricas reproducibles en reports/metrics.md
#   make test        pruebas del backend y del ai-service

COMPOSE      := docker compose
COMPOSE_GPU  := docker compose -f docker-compose.yml -f docker-compose.gpu.yml
# Para usar la GPU en index/eval/calibrate:  make eval GPU=1
ifeq ($(GPU),1)
  DC := $(COMPOSE_GPU)
else
  DC := $(COMPOSE)
endif

.PHONY: help env secrets up up-gpu down build logs ps gpu-check check-llm config-check index index-knowledge \
        calibrate seed seed-reset eval eval-quick test test-backend test-ai debug clean-data

help:
	@grep -E '^#   make' Makefile | sed 's/^#   //'

# Crea .env desde .env.example (o use: cp .env.lab.example .env) y reemplaza las claves de ejemplo por aleatorias.
env:
	@test -f .env || (cp .env.example .env && echo "Se creó .env a partir de .env.example.")
	@$(MAKE) --no-print-directory secrets

secrets:
	@if grep -q '^JWT_SECRET=CAMBIAR' .env; then sed -i "s/^JWT_SECRET=CAMBIAR.*/JWT_SECRET=$$(openssl rand -hex 32)/" .env; echo "JWT_SECRET aleatorio generado en .env"; fi
	@if grep -q '^POSTGRES_PASSWORD=CAMBIAR' .env; then sed -i "s/^POSTGRES_PASSWORD=CAMBIAR.*/POSTGRES_PASSWORD=$$(openssl rand -hex 16)/" .env; echo "POSTGRES_PASSWORD aleatoria generada en .env"; fi

up: env
	$(COMPOSE) up -d --build
	@echo "Frontend: http://localhost:$${FRONTEND_PORT:-8088}  (la primera vez el ai-service tarda en descargar modelos)"

up-gpu: env
	$(COMPOSE_GPU) up -d --build
	@echo "Frontend: http://localhost:$${FRONTEND_PORT:-8088}  (GPU)"

down:
	$(COMPOSE) down

build:
	$(DC) build

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

# Comprueba que Docker ve la GPU (requiere driver NVIDIA reciente + NVIDIA Container Toolkit / WSL2)
gpu-check:
	docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
	$(COMPOSE_GPU) run --rm --no-deps ai-service python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'disponible:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU')"
	$(COMPOSE_GPU) run --rm --no-deps --entrypoint nvidia-smi ollama

check-llm:
	$(COMPOSE) exec ollama ollama list
	$(COMPOSE) exec ollama ollama ps
	@curl -s http://localhost:$${AI_SERVICE_PORT:-8011}/model/info | python -m json.tool | grep -A8 '"llm"' || true

config-check:
	$(COMPOSE) config --quiet && echo "docker-compose.yml OK"
	$(COMPOSE_GPU) config --quiet && echo "docker-compose.yml + docker-compose.gpu.yml OK"

# Indexa casos (subconjunto HF) + conocimiento + imágenes demo, recalcula estadísticas y calibra umbrales.
# En equipos con poca RAM se detiene el ai-service mientras corre (los modelos se cargan una sola vez).
index:
	$(DC) stop ai-service
	$(DC) --profile tools run --rm indexer
	$(DC) run --rm --no-deps ai-service python scripts/calibrate.py
	$(DC) start ai-service

index-knowledge:
	curl -s -X POST http://localhost:$${AI_SERVICE_PORT:-8011}/reindex/knowledge

calibrate:
	$(DC) stop ai-service
	$(DC) run --rm --no-deps ai-service python scripts/calibrate.py
	$(DC) start ai-service

seed:
	$(COMPOSE) exec backend python -m app.seed

seed-reset:
	$(COMPOSE) exec backend python -m app.seed --reset

eval:
	$(DC) stop ai-service
	-$(DC) run --rm --no-deps ai-service python scripts/evaluate.py
	$(DC) start ai-service
	@echo "Resultados: reports/metrics.md, reports/metrics.json, reports/roc_curves.png, reports/confusion.png"

eval-quick:
	$(DC) stop ai-service
	-$(DC) run --rm --no-deps ai-service python scripts/evaluate.py --n-cls 100 --n-report 5 --n-timing 3
	$(DC) start ai-service

test: test-backend test-ai

test-backend:
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/backend/tests:/app/tests" --entrypoint python backend -m pytest -q tests -p no:cacheprovider -W ignore::DeprecationWarning

test-ai:
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/ai-service/tests:/app/tests" ai-service python -m pytest -q tests -p no:cacheprovider -W ignore::DeprecationWarning

# Publica Ollama en 127.0.0.1:11435 para depurar (nunca 11434)
debug:
	$(COMPOSE) -f docker-compose.yml -f docker-compose.debug.yml up -d ollama

# ¡Borra la base de datos, imágenes, índice y modelos descargados!
clean-data:
	$(COMPOSE) down -v
	@echo "Si usa carpetas locales (.docker-data), bórrelas a mano."
