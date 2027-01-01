# Apply the D435i Windows UVC metadata settings for exactly one connected serial.
# Mirrors the working cameras on this host. No driver or firmware installation.
[CmdletBinding()]
param([Parameter(Mandatory)][ValidatePattern('^\d{12}$')][string]$UsbSerial,
      [Parameter(Mandatory)][string]$Report, [switch]$Apply)
$ErrorActionPreference='Stop'
$root='HKLM:\SYSTEM\CurrentControlSet\Control\DeviceClasses\{e5323777-f976-4f5b-9b55-b94699c46e44}'
$parentId="USB\VID_8086&PID_0B3A\$UsbSerial"
$results=@()
try {
    $interfaces=@(Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match '^USB\\VID_8086&PID_0B3A&MI_(00|03)\\' } |
        Where-Object { (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_Parent).Data -eq $parentId })
    if ($interfaces.Count -ne 2) { throw "Expected exactly two present D435i interfaces for $parentId, found $($interfaces.Count)" }
    foreach ($dev in $interfaces) {
        $key=$root+'\##?#'+$dev.InstanceId.Replace('\','#')+'#{e5323777-f976-4f5b-9b55-b94699c46e44}'
        if ((Get-ItemProperty -LiteralPath $key).DeviceInstance -ne $dev.InstanceId) { throw 'Device instance mismatch' }
        $path=$key+'\#global\Device Parameters'
        $pins=if ($dev.InstanceId -like '*MI_00*') { @(0,1) } else { @(0) }
        foreach ($pin in $pins) {
            $name="MetadataBufferSizeInKB$pin"
            $old=(Get-Item -LiteralPath $path).GetValue($name)
            if ($null -ne $old -and $old -ne 5) { throw "Unexpected existing value $name=$old" }
            $results += [pscustomobject]@{path=$path; name=$name; before=$old; after=$old}
        }
    }
    if ($results.Count -ne 3) { throw 'Unexpected device pin count' }
    if ($Apply) {
        foreach ($r in $results) {
            if ($null -eq $r.before) {
                New-ItemProperty -LiteralPath $r.path -Name $r.name -PropertyType DWord -Value 5 | Out-Null
                $r.after=(Get-Item -LiteralPath $r.path).GetValue($r.name)
                if ($r.after -ne 5) { throw "Metadata setting did not persist" }
            }
        }
    }
    @{usbSerial=$UsbSerial;success=$true;apply=[bool]$Apply;values=$results} | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 -LiteralPath $Report
} catch {
    @{usbSerial=$UsbSerial;success=$false;error=$_.Exception.Message;values=$results} | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 -LiteralPath $Report
    throw
}
