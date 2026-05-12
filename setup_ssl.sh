#!/bin/bash
# Finalizing Groundr Ads Domain and SSL
DOMAIN="ads.groundrai.com"

echo "=== Updating Nginx Config ==="
cat > /tmp/groundr_nginx.conf << EOF
server {
    listen 80;
    server_name $DOMAIN;

    client_max_body_size 10M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 120s;
    }
}
EOF

sudo cp /tmp/groundr_nginx.conf /etc/nginx/sites-available/groundr
sudo nginx -t && sudo systemctl reload nginx

echo "=== Requesting SSL Certificate ==="
# Running certbot non-interactively
sudo certbot --nginx -d $DOMAIN --non-interactive --agree-tos --email ngosalwandoniza@gmail.com --redirect

echo "=== SSL_COMPLETE ==="
