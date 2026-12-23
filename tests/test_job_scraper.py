import pytest

from furats.intelligence.job_scraper import JobScrapeError, parse_job_html


def test_parse_json_ld_job_posting_wuzzuf_style():
    html = """
    <html>
      <head>
        <title>Senior Backend Engineer at Paymob | WUZZUF</title>
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "JobPosting",
          "title": "Senior Backend Engineer",
          "hiringOrganization": {"@type": "Organization", "name": "Paymob"},
          "description": "<p>We are hiring a Senior Backend Engineer skilled in Python, FastAPI, PostgreSQL, Docker, and AWS microservices.</p>"
        }
        </script>
      </head>
      <body><p>Noise</p></body>
    </html>
    """
    job = parse_job_html("https://wuzzuf.net/jobs/p/12345", html)
    assert job.source_site == "wuzzuf"
    assert job.title == "Senior Backend Engineer"
    assert job.company == "Paymob"
    assert "FastAPI" in job.description


def test_parse_blocked_captcha_raises_clean_error():
    html = "<html><body>Please verify you are human (cf-turnstile)</body></html>"
    with pytest.raises(JobScrapeError, match="CAPTCHA"):
        parse_job_html("https://www.indeed.com/viewjob?jk=abc", html)


def test_linkedin_job_id_and_guest_html_parser():
    from furats.intelligence.job_scraper import _extract_linkedin_job_id, _parse_linkedin_guest_html

    assert _extract_linkedin_job_id("https://www.linkedin.com/jobs/view/senior-backend-engineer-4123456789/") == "4123456789"
    assert _extract_linkedin_job_id("https://www.linkedin.com/jobs/collections/recommended/?currentJobId=4987654321") == "4987654321"

    guest_html = """
    <div class="top-card-layout">
      <h2 class="top-card-layout__title">Senior Backend Engineer</h2>
      <a class="topcard__org-name-link" href="#">Careem</a>
    </div>
    <div class="show-more-less-html__markup">
      <p>We are hiring a Senior Backend Engineer with Python, FastAPI, PostgreSQL, AWS, Docker, and Kubernetes experience.</p>
    </div>
    """
    job = _parse_linkedin_guest_html("https://www.linkedin.com/jobs/view/4123456789/", guest_html)
    assert job is not None
    assert job.title == "Senior Backend Engineer"
    assert job.company == "Careem"
    assert "Kubernetes" in job.description
