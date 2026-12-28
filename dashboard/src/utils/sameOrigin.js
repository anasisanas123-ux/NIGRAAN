// Refuse requests sent by another website open in the same browser.
module.exports = (req, res, next) => {
  const origin = req.get('origin');
  let host = null;
  try { host = origin ? new URL(origin).host : req.get('host'); } catch (_) { /* refused below */ }
  if (host === req.get('host')) return next();
  res.status(403).json({ success: false, error: 'Use the NIGRAAN dashboard for this action.' });
};
