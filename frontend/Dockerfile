# syntax=docker/dockerfile:1
# ---------- Stage 1 : build React (Vite) ----------
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

# ---------- Stage 2 : Nginx (statique + reverse proxy /api) ----------
FROM nginx:1.27-alpine AS runtime
# l'image officielle applique envsubst aux *.template au démarrage (seule BACKEND_URL est substituée)
ENV BACKEND_URL=http://backend:8000 NGINX_ENVSUBST_FILTER=BACKEND_URL
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- http://localhost/ >/dev/null || exit 1
