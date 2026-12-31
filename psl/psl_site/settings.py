"""Django settings for the PSL sign recognizer. Runs on your own PC only (localhost), no database needed."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = "psl-local-development-key-change-if-you-ever-publish-this"
DEBUG = True
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = ["recognizer"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",   # the page sends the CSRF token with every request
]
ROOT_URLCONF = "psl_site.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
}]
WSGI_APPLICATION = "psl_site.wsgi.application"
DATABASES = {}          # nothing is stored in a database
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
