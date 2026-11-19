Put extra CA certificates here as PEM files ending in `.crt` (for example an internal
GitLab CA, the model gateway's CA, or a TLS-inspecting proxy). They're added to the image's
system trust store at build time and used by git, pip, python-gitlab and the gateway client.
