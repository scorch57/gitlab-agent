## Review checklist

This team's merge requests are always reviewed by a human after you, so keep your review short
and only raise things you are confident about. Pay particular attention to:

- Input validation and authorization on any new or changed endpoint.
- Database migrations: they must be reversible and safe to run on a live system.
- Error handling: errors shouldn't be swallowed silently or leak internal details to users.
- New configuration or environment variables: they should be documented.
