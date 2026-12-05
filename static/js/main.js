/* HeartGuard AI — Main JavaScript */

// ── Mobile Sidebar Toggle ────────────────────────────
const hamburger = document.getElementById('hamburger');
const sidebar    = document.getElementById('sidebar');
const overlay    = document.getElementById('sidebarOverlay');

function openSidebar() {
  sidebar.classList.add('open');
  overlay.classList.add('show');
  document.body.style.overflow = 'hidden';
}

function closeSidebar() {
  sidebar.classList.remove('open');
  overlay.classList.remove('show');
  document.body.style.overflow = '';
}

if (hamburger) hamburger.addEventListener('click', openSidebar);
if (overlay)   overlay.addEventListener('click', closeSidebar);

// Close sidebar on nav click (mobile)
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => {
    if (window.innerWidth < 768) closeSidebar();
  });
});


// ── Page Load Animation ──────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Stagger animate cards
  const cards = document.querySelectorAll(
    '.feature-card, .kpi-card, .tip-card, .about-card, .metric-card, .step-card, .risk-level-card'
  );

  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry, idx) => {
        if (entry.isIntersecting) {
          setTimeout(() => {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
          }, idx * 80);
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.1 });

    cards.forEach(card => {
      card.style.opacity = '0';
      card.style.transform = 'translateY(20px)';
      card.style.transition = 'opacity 0.45s ease, transform 0.45s ease';
      observer.observe(card);
    });
  }

  // Highlight active nav on scroll (single page)
  const sections = document.querySelectorAll('section[id]');
  if (sections.length > 0) {
    const navObserver = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          document.querySelectorAll('.nav-item').forEach(n => {
            n.classList.remove('active');
          });
        }
      });
    }, { threshold: 0.5 });
    sections.forEach(s => navObserver.observe(s));
  }
});


// ── Smooth number counter ────────────────────────────
function animateCounter(el, target, duration = 1200, suffix = '') {
  const start = Date.now();
  const from  = 0;
  const update = () => {
    const elapsed = Date.now() - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3); // ease-out-cubic
    el.textContent = Math.round(from + (target - from) * eased) + suffix;
    if (progress < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}


// ── Tooltip helper ───────────────────────────────────
function createTooltip(text) {
  const tip = document.createElement('div');
  tip.className = 'tooltip';
  tip.textContent = text;
  tip.style.cssText = `
    position: fixed;
    background: #1A1D2E;
    color: #C5CDD8;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 0.78rem;
    pointer-events: none;
    z-index: 9999;
    border: 1px solid rgba(255,255,255,0.1);
    transform: translateX(-50%);
    white-space: nowrap;
  `;
  document.body.appendChild(tip);
  return tip;
}

document.querySelectorAll('[data-tooltip]').forEach(el => {
  let tip;
  el.addEventListener('mouseenter', e => {
    tip = createTooltip(el.dataset.tooltip);
  });
  el.addEventListener('mousemove', e => {
    if (tip) {
      tip.style.left = e.clientX + 'px';
      tip.style.top  = (e.clientY - 40) + 'px';
    }
  });
  el.addEventListener('mouseleave', () => {
    if (tip) { tip.remove(); tip = null; }
  });
});


// ── Form validation feedback ─────────────────────────
document.querySelectorAll('.form-input').forEach(input => {
  input.addEventListener('blur', () => {
    if (input.value.trim() === '' && input.required) {
      input.style.borderColor = 'var(--red)';
    } else {
      input.style.borderColor = '';
    }
  });
  input.addEventListener('focus', () => {
    input.style.borderColor = 'var(--red)';
  });
});


// ── Clipboard copy ───────────────────────────────────
function copyToClipboard(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const original = btn.innerHTML;
    btn.innerHTML = '<i class="fa-solid fa-check"></i> Copied!';
    setTimeout(() => { btn.innerHTML = original; }, 2000);
  });
}


// ── Print/Save result ────────────────────────────────
function printResult() {
  window.print();
}


// ── Theme: add print styles ──────────────────────────
const printStyle = document.createElement('style');
printStyle.textContent = `
  @media print {
    .sidebar, .mobile-header, .btn, .form-nav, .ri-actions { display: none !important; }
    .main-content { margin: 0; padding: 1rem; }
    body { background: white; color: black; }
    .result-hero, .result-card, .section-card { border: 1px solid #ddd; background: white; }
    .gradient-text { -webkit-text-fill-color: #E74C3C; }
  }
`;
document.head.appendChild(printStyle);


// ── Keyboard shortcuts ────────────────────────────────
document.addEventListener('keydown', e => {
  // Alt+P → predict page
  if (e.altKey && e.key === 'p') {
    window.location.href = '/predict';
  }
  // Alt+D → dashboard
  if (e.altKey && e.key === 'd') {
    window.location.href = '/dashboard';
  }
  // Escape → close sidebar on mobile
  if (e.key === 'Escape') {
    closeSidebar();
  }
});


// ── Loading indicator on nav ─────────────────────────
document.querySelectorAll('a.nav-item').forEach(link => {
  link.addEventListener('click', function() {
    const href = this.getAttribute('href');
    if (href && href !== '#') {
      this.style.opacity = '0.6';
    }
  });
});


// ── Auto-update time on dashboard ────────────────────
const timeEls = document.querySelectorAll('.live-time');
if (timeEls.length > 0) {
  function updateTimes() {
    const now = new Date();
    const str = now.toLocaleTimeString('en-IN');
    timeEls.forEach(el => { el.textContent = str; });
  }
  updateTimes();
  setInterval(updateTimes, 1000);
}


// ── Heartbeat animation on logo ───────────────────────
const logoIcon = document.querySelector('.logo-icon svg');
if (logoIcon) {
  setInterval(() => {
    logoIcon.style.filter = 'drop-shadow(0 0 8px rgba(231,76,60,0.6))';
    setTimeout(() => { logoIcon.style.filter = ''; }, 200);
    setTimeout(() => {
      logoIcon.style.filter = 'drop-shadow(0 0 8px rgba(231,76,60,0.4))';
      setTimeout(() => { logoIcon.style.filter = ''; }, 200);
    }, 350);
  }, 1500);
}


// ── Risk bar animation ─────────────────────────────────
document.querySelectorAll('.risk-bar').forEach(bar => {
  const w = bar.style.width;
  bar.style.width = '0';
  setTimeout(() => {
    bar.style.transition = 'width 0.8s ease';
    bar.style.width = w;
  }, 300);
});

// ── Result page: animate ri-bar-fill ─────────────────
document.querySelectorAll('.ri-bar-fill').forEach(bar => {
  const w = bar.style.width;
  bar.style.width = '0';
  setTimeout(() => {
    bar.style.width = w;
  }, 600);
});
