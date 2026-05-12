#!/bin/bash
# Finalizing Groundr root domain and SSL
DOMAIN="groundrai.com"

echo "=== Updating Nginx Config for root domain ==="
cat > /tmp/groundr_nginx.conf << EOF
server {
    listen 80;
    server_name $DOMAIN www.$DOMAIN;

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

echo "=== Requesting SSL Certificate for $DOMAIN ==="
sudo certbot --nginx -d $DOMAIN -d www.$DOMAIN --non-interactive --agree-tos --email ngosalwandoniza@gmail.com --redirect

echo "=== SSL_COMPLETE ==="
