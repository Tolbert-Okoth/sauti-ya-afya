import { MAX_AGE_MONTHS, MAX_COUGH_DAYS, ageInMonths, isKenyanPhone } from './imci.js';

// The caregiver's phone is optional (it is only for WhatsApp and calls), but checked when filled in.
// The engine takes children up to 18 years (216 months); cough days up to 365.
export function validateChild(child, now = new Date()) {
  const errors = {};
  if (!child.name.trim()) errors.name = 'errName';
  const months = ageInMonths(child.dob, now);
  if (!child.dob) errors.dob = 'errDob';
  else if (months === null) errors.dob = 'errDobFuture';
  else if (months > MAX_AGE_MONTHS) errors.dob = 'errDobOld';
  if (String(child.phone || '').trim() && !isKenyanPhone(child.phone)) errors.phone = 'errPhone';
  if (!child.county) errors.county = 'errCounty';
  if (child.chips?.includes('cough') && Number(child.coughDays) > MAX_COUGH_DAYS) errors.coughDays = 'errCoughDays';
  return errors;
}
