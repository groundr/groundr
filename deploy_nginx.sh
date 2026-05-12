#!/bin/bash
# Write Nginx config for Groundr ads instance
cat > /tmp/groundr_nginx.conf << 'EOF'
server {
    listen 80;
    server_name 51.20.117.80 ec2-51-20-117-80.eu-north-1.compute.amazonaws.com;

    client_max_body_size 10M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
    }
}
EOF

sudo cp /tmp/groundr_nginx.conf /etc/nginx/sites-available/groundr
sudo ln -sf /etc/nginx/sites-available/groundr /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx && echo "NGINX_OK"
